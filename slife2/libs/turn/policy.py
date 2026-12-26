"""The mechanical half of context engineering, as policies per surface.

**There is no overall context policy: context engineering is a tree of
surfaces, and each surface independently owns its selectable policies.**
`context.yaml` (a home file beside `slife2.yaml`,
`slife2.libs.host.context_config`) is laid out as that tree.  Today:

* `tool_schema` holds `tool_load`, which decides which tool schemas the model
  holds and the cap (`tool_load_policy`); its shipped kind is
  `autoload_unload` — the names that start loaded, and the least-recently-used
  eviction and model unload past `threshold`.
* `messages` holds two sub-surfaces.  `tool_result` decides how an oversized
  tool result enters the conversation; its kinds are `keep_head_dump` — the
  head of the output and the file the whole of it was dumped to — and
  `keep_head_tail_dump`, which splits the window between the head and the tail
  and omits the middle, with the same dump address.  The shipped file selects
  `keep_head_tail_dump`.
  `live_context` decides what conversation the model is sent.  A `live_context`
  policy is a dual-granularity contract: a turn-granularity rebuild and a
  message-granularity compaction, used together.  The rebuild decides what the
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
  **The message-id scheme is the policy's too**: compaction is defined in terms
  of the live ids the view annotates (`[MESSAGE:{"id": …}]`), so a policy names
  a saved turn's messages (`turn_message_id`), derives the running turn's ids
  (`live_id`), offers the candidates, checks a selection against them, and
  advertises the `_context_compact` schema whose rules describe that scheme
  (`compact_schema`) — a kind that does not annotate the ids cannot be
  compacted.  Both halves are values here so the live path and the offline
  replay (`slife2.lab.replay`) run the *same* code instead of two copies.

**The same kind may be defined more than once with different parameters** —
`dual_granularity` and `dual_granularity_tight` are two selectable, comparable
policies — and a new kind is registered here with the surface's registry.  The
shipped `dual_granularity` reproduces the behaviour both halves had before the
seam existed: a turn is one unit of cost, membership and rendering — its whole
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

from slife2.libs.harness import dumps
from slife2.libs.turn import compact
from slife2.libs.turn import context as decisions
from slife2.libs.turn.messages import Message
from slife2.libs.turn.tokens import estimate_turn_tokens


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


@dataclass(frozen=True)
class DualGranularityPolicy:
    """The shipped kind: turns are rebuilt whole, messages are compacted from the view.

    The rebuild half is the expression the rebuild used before the seam existed —
    `int(prompt_window * ceiling) - base_cost`, `fit_budget` for a question and
    `fit_window` for a period, `messages_from_turns(...)` (one row is one whole
    turn, so a rebuilt list is complete without repair) — and the
    compaction half is the expression the live view used: the conversation minus
    the hidden ids (`compact.view`), the due check and projection
    (`compact.due`), the whole-exchange rule (`split_exchanges` over the
    selection), and the estimate of the view left (`view_usage`).  **The
    message-id scheme is this kind's too** (`compact.turn_message_id`,
    `compact.live_id`, `compact.live_schema`): the `{turn_id}.{index}` /
    `cur.{index}` spelling, the `[MESSAGE:{"id": …}]` annotation and the
    `_context_compact` schema all come from `slife2.libs.turn.compact`, so the
    view, the events, a rebuilt row and the tool's schema cannot disagree about
    which id names which message.  A definition selecting it changes nothing an
    agent or an operator can observe.
    """

    name: str = "dual_granularity"
    settings: MessagesSettings = field(default_factory=MessagesSettings)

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
        return decisions.messages_from_turns(
            rows, head=head, message_id=self.turn_message_id
        )

    def turn_message_id(self, turn_id: int, index: int) -> str:
        return compact.turn_message_id(turn_id, index)

    def live_id(self, messages: Sequence[Message], index: int) -> str:
        return compact.live_id(messages, index)

    def compact_schema(self) -> dict[str, Any]:
        return compact.live_schema()

    def compact_view(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
    ) -> list[Message]:
        return compact.view(messages, hidden)

    def compact_selectable(self, view: Sequence[Message]) -> list[str]:
        return compact.candidates(view)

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

    def compact_unknown(
        self,
        selectable: Collection[str],
        ids: Collection[str],
        hidden: Collection[str] = (),
    ) -> list[str]:
        return compact.unknown_ids(selectable, ids, hidden)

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


#: Production's shipped `messages.live_context` definition, for a config that names no file
#: (the loader's test base) and for the built-in `dual_granularity` definition.
DUAL_GRANULARITY = DualGranularityPolicy()

#: How many function tools the model's list may hold before the least recently
#: used are evicted.  The number came from watching a real tool set; nothing
#: about slife2 is a reason to differ.
DEFAULT_TOOL_LOAD = 100

#: The tools every configuration starts with in the model's list, **and the one
#: part of `tool_schema.tool_load.autoload` that is not the operator's choice**.
#:
#: Each is here because something *else* refers to it by name, or because a model
#: without it cannot reach what it can see — so a list without one would not be
#: a smaller list, it would be a broken one:
#:
#: * `tool_search` and `func_tool_load` are how a model reaches anything that is
#:   not already in front of it.  A model that has quietly lost them has no way
#:   to find the rest, which is the failure SDD §7.1 is built around.
#: * `tool_list` is the other way to reach the rest: what is installed, in
#:   pages, with no words needed.
#: * `func_tool_unload` is the model's own way to take tools out of its list.
#: * `_check_new_input` is written into conversations as a tool pair — a request
#:   that omitted it is a 400 the model could not have avoided.
#: * `skill_use` reads the playbooks every session is meant to reach for.
#: * `check_async` and `cancel_async` are the only tools that can use the task id
#:   an `_async` call returns.
#: * `context_usage` is the only read of how full the turn's view is.
#:
#: **Spelled here rather than imported from the skills plugin**, because this
#: module is a library and `slife2.plugins.skills.playbooks` is a plugin.  The
#: two spellings are held together by `tests/libs/host/test_config.py`; the hub
#: reads the list itself from the store (`ToolStore.autoload`), and refuses an
#: unload of any name on it, so the tools that start loaded, the tools the
#: budget may not evict and the tools the model may not unload are one list.
REQUIRED_AUTOLOAD: tuple[str, ...] = (
    "tool_search",
    "tool_list",
    "func_tool_load",
    "func_tool_unload",
    "_check_new_input",
    "_context_compact",
    "_context_rebuild",
    "context_usage",
    "skill_use",
    "check_async",
    "cancel_async",
)


@dataclass(frozen=True)
class ToolLoadSettings:
    """The `tool_schema.tool_load` policy's parameters.

    **A cap, because the list goes out with every request.**  The tools the model
    has loaded are re-sent on every model call, so an unbounded loaded set is an
    unbounded prompt — and the thing that makes the bound bearable is that being
    evicted costs a `tool_search` and a `func_tool_load`, not a capability.

    **`autoload` is the list that starts loaded and is never evicted.**  It is a
    list of *tool names*, as the model calls them (`turn_read`, or
    `serper__search` for somebody else's server).  Everything not named here is
    discoverable by `tool_search` and callable once found, and is a candidate for
    the budget.  Taking a name off the list does not unload it: the loaded set
    is the model's once the list has seeded it.

    The names in `REQUIRED_AUTOLOAD` must be present: a configuration that leaves
    one out fails the start rather than quietly producing a model that cannot
    manage its own list.  The operator's own entries are added to those; the
    shipped `context.yaml` names the working set this machine's agent uses every
    session.
    """

    threshold: int = DEFAULT_TOOL_LOAD
    autoload: tuple[str, ...] = REQUIRED_AUTOLOAD


class ToolLoadPolicy(Protocol):
    """What a `tool_schema.tool_load` policy carries: its name, kind and settings."""

    @property
    def name(self) -> str:
        """The definition's name, as `tool_load.policy` spells it."""
        ...

    @property
    def kind(self) -> str:
        """The implementation's name, as `kind:` in a definition spells it."""
        ...

    @property
    def settings(self) -> ToolLoadSettings:
        """The definition's parameters."""
        ...


@dataclass(frozen=True)
class AutoloadUnloadPolicy:
    """The shipped tool-load kind: autoload names, then unload past the cap.

    A tool starts loaded when its name is in `autoload`; past `threshold` the
    least recently used are evicted by a load, and `func_tool_unload` is the
    model's own unload.  The names in `autoload` are neither evicted nor
    unloadable.
    """

    name: str = "default"
    settings: ToolLoadSettings = field(default_factory=ToolLoadSettings)

    @property
    def kind(self) -> str:
        return "autoload_unload"


#: Production's shipped `tool_load` definition.
AUTOLOAD_UNLOAD = AutoloadUnloadPolicy()

#: How much of one tool result a model is handed, **in UTF-8 bytes**.  One
#: number for both sides: the harness spends it on the head it carries for a
#: result too large for the conversation, and the tools that hand text back —
#: the cabinet's readers and `dump_read`/`dump_grep` — cap themselves with it.
#: Two numbers would be two answers to "how much fits", and the failure is a
#: loop with this system's machinery at both ends.
#:
#: **A size bound, not a token accounting.**  The context rebuild's `ceiling` is
#: the token guard; this is the per-result cap that keeps one output from
#: carrying a conversation on its own.  Bytes are the unit because they need no
#: vocabulary, cost one expression to measure, and track text volume across
#: scripts (a CJK character is three bytes where an ASCII one is one).
DEFAULT_TOOL_RESULT_BYTES = 32_768

#: The smallest window that can hold the *address* and still show a head.  The
#: marker and the sentence that says where the rest is — about 400 bytes for a
#: long provider call id and the home-relative path — cannot give a model a
#: readable head below 2 KiB.
MIN_TOOL_RESULT_BYTES = 2_048


@dataclass(frozen=True)
class ToolResultSettings:
    """The `messages.tool_result` policy's parameters.

    **This is a bound on what enters a context, and not a judgement about what a
    tool returned.**  Whether an output is the right length is the tool
    designer's business; what the harness owns is the context that has to carry
    it and the whole of what was returned, and the two are answered separately —
    the whole is kept where there is a cabinet (a dump) and over the bound the
    model is handed a fixed window of it (its head, or its head and tail) with
    the call id that reads the rest.  An agent task writes no dumps and records
    no messages, so its over-size result is cut instead, with a marker that
    promises no file (§5.2.4).

    There is deliberately no "off".  A window with no bound is the whole output,
    which is the thing this exists to prevent.
    """

    bytes: int = DEFAULT_TOOL_RESULT_BYTES


class ToolResultPolicy(Protocol):
    """What a `messages.tool_result` policy carries: its name, kind and settings.

    The policy also owns the **fitting** of an oversized result: given the
    call's id, the whole output, the dump's path and size, and the byte budget,
    it answers what the conversation carries.  Both shipped kinds keep the
    address and the dump; they differ only in which part of the output they
    keep inside the budget.
    """

    @property
    def name(self) -> str:
        """The definition's name, as `messages.tool_result`'s `policy` spells it."""
        ...

    @property
    def kind(self) -> str:
        """The implementation's name, as `kind:` in a definition spells it."""
        ...

    @property
    def settings(self) -> ToolResultSettings:
        """The definition's parameters."""
        ...

    def fit(self, *, call: str, text: str, where: str, size: int, budget: int) -> str:
        """What the conversation carries for an over-budget result and its dump."""
        ...


@dataclass(frozen=True)
class KeepHeadDumpPolicy:
    """The shipped tool-result kind: keep the head, truncate, dump the whole.

    An output over `bytes` is dumped whole to the cabinet and the conversation
    carries its head plus the `[DUMP:…]` address (`slife2.libs.harness.dumps`).
    """

    name: str = "keep_head_dump"
    settings: ToolResultSettings = field(default_factory=ToolResultSettings)

    @property
    def kind(self) -> str:
        return "keep_head_dump"

    def fit(self, *, call: str, text: str, where: str, size: int, budget: int) -> str:
        return dumps.window(call=call, text=text, where=where, size=size, budget=budget)


@dataclass(frozen=True)
class KeepHeadTailDumpPolicy:
    """The head-and-tail tool-result kind: keep both ends, omit the middle.

    The same bound, dump and `[DUMP:…]` address as `keep_head_dump`; the
    conversation's bytes are split between the output's head and tail, and a
    bracketed sentence says how many characters were omitted between them.
    """

    name: str = "keep_head_tail_dump"
    settings: ToolResultSettings = field(default_factory=ToolResultSettings)

    @property
    def kind(self) -> str:
        return "keep_head_tail_dump"

    def fit(self, *, call: str, text: str, where: str, size: int, budget: int) -> str:
        return dumps.head_tail(
            call=call, text=text, where=where, size=size, budget=budget
        )


#: The head-only `tool_result` definition, kept selectable beside the shipped one.
KEEP_HEAD_DUMP = KeepHeadDumpPolicy()

#: Production's shipped `tool_result` definition (the head and tail).
KEEP_HEAD_TAIL_DUMP = KeepHeadTailDumpPolicy()

#: Every policy kind a `messages.live_context` definition may name, by its `kind:`.
MESSAGES_POLICY_KINDS: dict[str, Callable[[str, MessagesSettings], MessagesPolicy]] = {
    DUAL_GRANULARITY.kind: DualGranularityPolicy,
}

#: Every policy kind a `tool_load` definition may name.
TOOL_LOAD_POLICY_KINDS: dict[str, Callable[[str, ToolLoadSettings], ToolLoadPolicy]] = {
    AUTOLOAD_UNLOAD.kind: AutoloadUnloadPolicy,
}

#: Every policy kind a `tool_result` definition may name.
TOOL_RESULT_POLICY_KINDS: dict[
    str, Callable[[str, ToolResultSettings], ToolResultPolicy]
] = {
    KEEP_HEAD_DUMP.kind: KeepHeadDumpPolicy,
    KEEP_HEAD_TAIL_DUMP.kind: KeepHeadTailDumpPolicy,
}


def _build(
    surface: str,
    kinds: Mapping[str, Callable[[str, Any], Any]],
    name: str,
    kind: str,
    settings: Any,
) -> Any:
    """One named definition on *surface*: *name* over the *kind* implementation."""
    builder = kinds.get(kind)
    if builder is None:
        known = ", ".join(sorted(kinds))
        raise ValueError(
            f"{surface}: unknown policy kind {kind!r}; known kinds: {known}"
        )
    return builder(name, settings)


def messages_policy_kinds() -> tuple[str, ...]:
    """The registered `messages` kinds, sorted — what an unknown kind is refused with."""
    return tuple(sorted(MESSAGES_POLICY_KINDS))


def tool_load_policy_kinds() -> tuple[str, ...]:
    """The registered `tool_load` kinds, sorted."""
    return tuple(sorted(TOOL_LOAD_POLICY_KINDS))


def tool_result_policy_kinds() -> tuple[str, ...]:
    """The registered `tool_result` kinds, sorted."""
    return tuple(sorted(TOOL_RESULT_POLICY_KINDS))


def build_messages_policy(
    name: str, kind: str, settings: MessagesSettings
) -> MessagesPolicy:
    """One named `messages.live_context` policy definition."""
    return _build("messages.live_context", MESSAGES_POLICY_KINDS, name, kind, settings)


def build_tool_load_policy(
    name: str, kind: str, settings: ToolLoadSettings
) -> ToolLoadPolicy:
    """One named `tool_load` policy definition."""
    return _build("tool_schema.tool_load", TOOL_LOAD_POLICY_KINDS, name, kind, settings)


def build_tool_result_policy(
    name: str, kind: str, settings: ToolResultSettings
) -> ToolResultPolicy:
    """One named `tool_result` policy definition."""
    return _build(
        "messages.tool_result", TOOL_RESULT_POLICY_KINDS, name, kind, settings
    )
