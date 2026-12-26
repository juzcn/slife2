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

import json
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from slife2.libs.plugin.protocol import unreadable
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


class MessagesSettings(Protocol):
    """The settings attributes shared code reads from any live_context policy.

    A kind owns its own settings class (`DualGranularitySettings`,
    `slife2.libs.live_context.kinds.dual_granularity.settings`); the hosts, the
    context plugin's retrieval and the replay read these six attributes through
    this protocol, so a different kind keeps the same knobs where the shared
    code needs them and adds its own fields beside them.
    """

    @property
    def ceiling(self) -> float: ...

    @property
    def recall_page_limit(self) -> int: ...

    @property
    def min_similarity(self) -> float: ...

    @property
    def keyword_weight(self) -> float: ...

    @property
    def rerank_min_score(self) -> float: ...

    @property
    def compact_at(self) -> float: ...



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


# ── the runtime seam ─────────────────────────────────────────────────────────
#
# The policy above is pure arithmetic.  Everything else a kind does — the live
# state it keeps on a conversation, the decision call's input shaping, the
# rebuild and trim pipelines, the tool bodies — is its *runtime*: one object per
# kind, two halves in the same package.  The agent-side half is called while a
# turn runs (`plugins/agent`, `plugins/agent_task`, `libs/turn/runtime`); the
# store-side half is called by the context plugin's RPC endpoints.  Hosts
# resolve the runtime from the policy's kind through `registry.kind_runtime`, so
# no shared module imports a kind package and changing one kind cannot touch
# another.


@dataclass(frozen=True)
class DecisionTool:
    """The forced tool of one decision call: the name, description and schema the model sees."""

    name: str
    description: str
    schema: Mapping[str, Any]


@dataclass(frozen=True)
class DecisionCall:
    """One decision call's whole input, as its kind shaped it.

    `messages` is the complete message list the model server is sent — the kind
    already appended its instruction and shaped the material — and `kind` is
    the model server's log label (`decision`, `compactor`, `screen`).  The
    plugin supplies only the transport: the forced tool call and the reply's
    raw argument text.
    """

    messages: list[dict[str, Any]]
    tool: DecisionTool
    kind: str


@dataclass(frozen=True)
class DecisionMaterial:
    """The material one decision call decides over, as the kind's store half prepared it.

    `messages` is the list the kind shapes into its decision call (dual: the
    conversation or the annotated view; message_granularity: the page's document
    message); `selectable` is the live ids the kind offers a selector; `usage`
    is the context figure the instruction prints.
    """

    messages: list[dict[str, Any]] = field(default_factory=list)
    selectable: list[str] = field(default_factory=list)
    usage: str = ""


class Unanswered(RuntimeError):
    """A decision reply that is not the forced call: the provider answered,
    but not with the call this decision can read.

    **An answer, not a provider failure.**  No tool call at all, or a call to
    another tool — the continuation a tool-heavy conversation falls into, which
    is the failure the forced choice exists to prevent.  Reading the other
    call's arguments as a decision would attribute a `{}` or an empty selection
    to the model, so the reason is reported and no arguments are handed on; the
    harness writes the tool pair's result as `argument assembly failed: <reason>`
    instead of running the tool on an empty call.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class ToolRefusal(Exception):
    """A harness tool call that cannot be applied, in the tool's own words.

    The sentence is the kind runtime's; the exception type the server raises is
    the host's (`ToolError` on the agent server, `ToolFailed` on a task), so the
    kind package carries the wording without importing either plugin.
    """


@dataclass(frozen=True)
class HelperReply:
    """One helper's raw answer: the forced call's arguments, or its LLM failure.

    `arguments` is the raw argument text the forced call returned (or the
    mapping an injected model answered with); `failure` is `""` for an answer,
    otherwise why the helper's model call produced none.  Nothing is parsed
    here: what the model returned goes to the harness tool, which is the one
    check.
    """

    arguments: Any = ""
    failure: str = ""


@dataclass(frozen=True)
class HelperArguments:
    """What the harness passes to a tool after its helper ran.

    `arguments` is the tool call's argument mapping; `failure` is `""` on
    success, otherwise the pair result the harness writes instead of executing
    the tool (`argument assembly failed: <reason>; <outcome>`).
    """

    arguments: dict[str, Any] = field(default_factory=dict)
    failure: str = ""


@dataclass(frozen=True)
class Restored:
    """A conversation put back on the context it had when it last stopped.

    `state` is the kind's decoded live state; `context_tokens` is the last
    restored turn's own figure — the number a status bar would show — or 0 when
    no size was measured.
    """

    messages: list[Message]
    state: Any
    context_tokens: int


@dataclass(frozen=True)
class Rebuilt:
    """What a turn runs on after the decision was made.

    `state` is the kind's decoded live state after the decision; `covered`
    counts the rebuilt messages before the caller's carried tail — the turn
    running's messages, from its opening user message on — which the store
    re-appended verbatim.  The decision's own counts and statuses travel here
    rather than as an event: the call is a harness tool's, and the pair it
    writes is what reports it.
    """

    messages: list[Message]
    state: Any
    covered: int
    changed: bool
    #: How many of the caller's turns the final selection kept, and how many
    #: the caller held before it; `kept` and `recalled` are the final
    #: selection's two halves and sum to the report's "final keep F".
    kept: int
    in_hand: int
    #: The turns in the log beyond the context — the whole set a recall
    #: condition filters.  The changed report's "recalled 0/90" is read from this
    #: figure.
    outside: int
    recalled: int
    #: How many of the caller's turns the first keep kept, and how many turns
    #: the recall funnel brought in before the screen.  The report's
    #: "keep in hand K/M" and "recalled R/O" are read from these;
    #: `kept` and `recalled` above are the final selection's two halves.
    keep_in_hand: int
    recalled_pool: int
    rerank: str
    #: Why there was no decision: `""` when the model answered, otherwise the
    #: provider's failure text (`failure_text`) or the parser's refusal.  The
    #: words ride the pair's report, so a person reads the same reason the log
    #: carries.
    decision: str
    #: Which no-op the answer was, when nothing changed: `"asked"` (the decision
    #: wants exactly what is in hand), `"recalled"` (a recall ran and found
    #: nothing), `"unknown"` (a keep-list naming no turn in hand) or
    #: `"unfetchable"`.  `""` on a changed answer.  The report names it so four
    #: different facts are not one "unchanged" sentence.
    reason: str = ""
    #: Why the recall screen could not judge (`"failed"` / `"unreadable"`), or
    #: `""` when it ran or there was nothing to screen.  Carried on the answer
    #: like `rerank`: a screen that fell back to the recalled candidates is a
    #: fact the report names, not one it silently absorbs.
    screen: str = ""
    #: The recall's headroom status: `"none"` when the kept turns already use
    #: the recall's budget and no recall was run, otherwise `""`.
    headroom: str = ""
    #: The turns the recall found but the budget could not add, in the order
    #: the recall ranked them; the report names them for `turn_read`.
    over_budget: tuple[int, ...] = ()


@dataclass(frozen=True)
class Applied:
    """A rebuild already applied to a live view, and the answer it owes.

    `opening` is the running turn's first message in the *new* list — the index
    the agent server keeps as its turn's opening, and the one an agent task does
    not need.  `text` is the model-facing report, built from the list as it
    stands.
    """

    rebuilt: Rebuilt
    opening: int
    text: str


class ContextTransport(Protocol):
    """The host's seam to the context plugin, as a kind's agent-side half reads it."""

    async def context_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """One context-plugin RPC, as its structured answer payload."""
        ...

    async def helper_reply(
        self, helper: str, arguments: dict[str, Any]
    ) -> HelperReply:
        """One `__<tool>_helper` call: its raw answer, or its LLM failure."""
        ...


@dataclass
class AgentContext:
    """What the agent-side half of a kind's runtime is handed while one turn runs.

    The state and the message list are the host's live objects and the runtime
    mutates them in place; the transport is the host's RPC seam to the context
    plugin; `live` is the running loop (for its declared tools and last
    measured call), None before it is built.
    """

    identity: tuple[str, str]
    policy: MessagesPolicy
    state: Any
    messages: list[Message]
    model: str
    prompt_window: int
    context_tokens: int
    live: Any | None
    transport: ContextTransport
    logger: logging.Logger
    #: How a log line names this turn: `describe((agent, subagent))` for an
    #: agent's conversation, the task's own name for an agent task.
    subject: str = ""
    #: Whether a rebuild publishes its selection to the conversation's stored
    #: live context (False for an agent task's private clone).
    publish: bool = True
    #: Whether a compaction report says the turn is recorded (False for a task,
    #: which stores no row).
    recorded: bool = True


@dataclass
class StoreServices:
    """What the context plugin hands a kind's store-side runtime for one call.

    The plugin owns the store, the model transport and the embedder/reranker
    connections; the runtime owns the pipeline.  The `ask`, `select` and
    `screen` seams take `(agent, subagent, model, material, *, usage="")`
    (screen without `usage`) and answer the forced tool call's raw argument
    text.
    """

    policy: MessagesPolicy
    store: Any
    agent: str
    subagent: str
    model: str
    prompt_window: int
    context_tokens: int
    ask: Callable[..., Awaitable[str]]
    select: Callable[..., Awaitable[str]]
    screen: Callable[..., Awaitable[str]]
    embedder: Callable[[], Awaitable[Any]]
    rerank: Callable[[str, list[str], int], Awaitable[list[tuple[int, float]] | None]]
    trace: Callable[[dict[str, Any]], Awaitable[None]]
    tracing: bool
    logger: logging.Logger


class MessagesRuntime(Protocol):
    """One kind's flow: the agent-side turn helpers and the store-side pipeline.

    Identity sits on `registry.KindSpec.runtime` — the factory the hosts call
    with the selected policy.  Shared code reads this protocol and nothing else
    of the kind; `registry.py` is the only module that imports a kind package.
    """

    policy: MessagesPolicy

    # ── live state: codec and view ──────────────────────────────────────

    def fresh_state(self) -> Any:
        """A brand-new conversation's live state."""
        ...

    def initial_state(
        self, turn_ids: Sequence[int], messages: Mapping[int, Sequence[Any]]
    ) -> Any:
        """The live state selecting those saved turns (the eval lane's starting context).

        `turn_ids` is the ordered saved turns; `messages` maps each turn id to
        its stored messages (a message count is enough for a kind whose state
        names messages).
        """
        ...

    def encode_state(self, state: Any) -> Any:
        """The persisted JSON payload of *state* — what `context.turn_ids` stores.

        The store is policy-transparent and keeps the value opaque, so a kind
        stamps its own kind inside the payload (with its state) and refuses a
        payload stamped for another kind in `decode_state`.
        """
        ...

    def decode_state(self, payload: Any) -> Any:
        """The live state a persisted payload describes; a damaged one is a ValueError.

        A payload written by another kind is refused here with its remedy
        (`ValueError`), never guessed at.
        """
        ...

    def new_turn(self, state: Any) -> None:
        """Reset the turn-scoped fields (the hidden set, the hold, the rebuild flag)."""
        ...

    def on_turn_saved(
        self, state: Any, turn_id: int, messages: Sequence[Any]
    ) -> None:
        """After a turn's save: the new turn joins the live context's state.

        `messages` is the saved turn's messages — `Message` objects on the agent
        server's in-memory path, record dicts from the store's save — a kind
        that names messages counts them.
        """
        ...

    def opening(self, state: Any) -> int:
        """The index where the running turn's opening sits in the host's list."""
        ...

    def set_opening(self, state: Any, index: int) -> None:
        """Move the running turn's opening index."""
        ...

    def state_turns(self, state: Any) -> list[int]:
        """The saved turns the live state is made of, for logging and the eval lane."""
        ...

    def present(self, messages: Sequence[Message], state: Any) -> list[Message]:
        """The messages the model is sent: the live list projected by the kind's view."""
        ...

    def live_id(self, messages: Sequence[Message], index: int) -> str:
        """The id the loop's events and a compaction name the message at *index* with."""
        ...

    # ── agent side ──────────────────────────────────────────────────────

    async def restore(
        self,
        transport: ContextTransport,
        identity: tuple[str, str],
        messages: Sequence[Message],
    ) -> Restored:
        """Put a conversation back on the context it had when it last stopped."""
        ...

    async def boundary_call(self, ctx: AgentContext) -> Any | None:
        """The once-per-turn selection call at an iteration boundary, or None.

        An `AutoCall` (or None); returned as `Any` here because
        `slife2.libs.turn.loop.AutoCall` is the host's value object.
        """
        ...

    async def trim_call(self, ctx: AgentContext) -> Any | None:
        """The automatic transient-selection call when the threshold is due, or None."""
        ...

    async def apply_tool(
        self, ctx: AgentContext, name: str, arguments: Mapping[str, Any]
    ) -> str:
        """The body of one harness tool the kind owns: apply it and answer its report."""
        ...

    # ── the decision call's shaping ─────────────────────────────────────

    def decision_call(self, role: str, material: DecisionMaterial) -> DecisionCall:
        """The forced decision call for *role* over *material*, as the kind shapes it."""
        ...

    # ── store side (used by the context plugin's RPC endpoints) ─────────

    async def store_restore(
        self,
        services: StoreServices,
        stored: Any | None,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """The `restore` RPC's answer from the stored live state (`None`: no row yet)."""
        ...

    async def store_rebuild(
        self,
        services: StoreServices,
        messages: list[dict[str, Any]],
        state: Any,
        carried: int,
        publish: bool,
        selection: Any,
    ) -> dict[str, Any]:
        """The `rebuild` RPC's answer: the whole keep → recall → screen → render pipeline."""
        ...

    async def store_helper(
        self,
        services: StoreServices,
        role: str,
        messages: list[dict[str, Any]],
        selectable: list[str] | None,
    ) -> dict[str, Any]:
        """The `__<tool>_helper` RPC's answer: `arguments` or its LLM `failure`."""
        ...

    async def store_trim(
        self,
        services: StoreServices,
        messages: list[dict[str, Any]],
        state: Any,
        hidden: list[str],
        carried: int = 0,
    ) -> dict[str, Any]:
        """The `trim` RPC's answer: the transient selection over the live view.

        `messages` is the live list, `state` the caller's live state payload,
        `hidden` the ids this turn has already hidden from its view and
        `carried` how many messages at the end are the running turn's tail.
        """
        ...

    # ── the offline replay ──────────────────────────────────────────────

    def replay_event(
        self,
        event: Mapping[str, Any],
        store: Any,
        *,
        ceiling: float | None = None,
        relevant: Sequence[int] = (),
    ) -> dict[str, Any]:
        """One recorded rebuild event put through this policy, as a `Replayed` field dict.

        A kind whose trace is not the rebuild envelope raises `ValueError`
        (`slife2.lab.replay` records that as an unreplayable event), so the
        offline lane is per kind like every other decision.
        """
        ...


# ── shared wire and arithmetic helpers ───────────────────────────────────────


def read_messages(payload: Mapping[str, Any]) -> list[Message]:
    """The messages an answer carries, refused unless every one is a mapping.

    **A list of something else is not a short list.**  `Message.from_wire`
    reads a mapping; a string or a number in its place used to raise
    `AttributeError` out of the restore, which is an internal error rather than
    the sentence a build mismatch earns.  The whole list is checked before any
    of it is adopted, so a damaged answer cannot half-replace a conversation.
    """
    raw = payload.get("messages")
    if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
        raise unreadable("the context store", "return a message list", dict(payload))
    try:
        return [Message.from_wire(item) for item in raw]
    except (AttributeError, KeyError, TypeError) as exc:
        # A mapping whose own fields are the wrong shape is the same damage
        # one level down: the type name is a traceback, not an answer.
        raise unreadable(
            "the context store", "return a message list", dict(payload)
        ) from exc


def read_turn_ids(payload: Mapping[str, Any], key: str = "turn_ids") -> list[int]:
    """The turn ids an answer carries: whole ints, never bools or text.

    **A damaged id is not a turn.**  `true` is an `int` to `isinstance` and
    would name turn 1, a string is coerced by `int()`, and a float truncates —
    each becomes a real id in the live state, and the next rebuild that
    publishes anything writes that id into the stored live context.  The two
    other readers of a store-written id (`Recorder.remember_turn`,
    `TurnRuntime.context_compact_helper`) already refuse these; a restore is the
    same question asked earlier, so it is answered the same way (SDD Appendix C).
    """
    raw = payload.get(key)
    if not isinstance(raw, list):
        raise unreadable("the context store", "return a turn-id list", dict(payload))
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, int):
            raise unreadable(
                "the context store", "return a turn-id list", dict(payload)
            )
    return list(raw)


def read_count(payload: Mapping[str, Any], key: str) -> int:
    """One rebuild count, refused unless it is the int the store writes.

    `True` would read as 1 and `"2"` as 2; both would put a figure nobody
    reported on the `kept …` line, which is the report's whole content.
    """
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise unreadable(
            "the context store", "report the rebuild's counts", dict(payload)
        )
    return value


def context_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """The messages as the context plugin's RPC hops carry them.

    **The wire plus the two derived fields a rebuild must hand back unchanged.**
    `channel` is the display metadata a cut-in pair's tool message carries and a
    rebuilt transcript draws its bubble from; `_mid` is the live id the view
    annotates and a selection names.  Neither is stored and neither goes to a
    provider, so `Message.to_wire` omits them and `to_record` keeps only the
    first.  A hop that dropped them stripped the live list of its history's ids
    and of a folded cut-in's channel.
    """
    payloads: list[dict[str, Any]] = []
    for message in messages:
        payload = message.to_record()
        if message.mid:
            payload["_mid"] = message.mid
        payloads.append(payload)
    return payloads


def helper_fields(
    identity: tuple[str, str],
    messages: list[dict[str, Any]],
    model: str,
    context_tokens: int,
    prompt_window: int,
    *,
    selectable: list[str] | None = None,
) -> dict[str, Any]:
    """The arguments every helper call carries, plus `selectable` when asked."""
    payload: dict[str, Any] = {
        "agent": identity[0],
        "subagent": identity[1],
        "messages": messages,
        "model": model,
        "context_tokens": context_tokens,
        "prompt_window": prompt_window,
    }
    if selectable is not None:
        payload["selectable"] = selectable
    return payload


def selection_from_arguments(arguments: Any, field: str) -> dict[str, Any]:
    """A decision's raw arguments as a **non-empty** tool-call argument mapping.

    A transport conversion, not a legality check.  A JSON-object text is passed
    as the object; anything else is wrapped in `field`, so the tool sees the
    value the decision model gave and answers with its own refusal.  The result
    is never `{}`: the tool call must carry arguments, and a failure is one of
    them.
    """
    if isinstance(arguments, dict):
        return (
            arguments if arguments else {field: "the decision returned an empty object"}
        )
    if isinstance(arguments, str) and arguments:
        try:
            parsed = json.loads(arguments)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and parsed:
            return parsed
        if isinstance(parsed, dict):
            return {field: "the decision returned an empty object"}
        return {field: arguments}
    return {field: "the decision returned no arguments"}


def measured_tokens(live: Any | None, fallback: int) -> int:
    """The newest measured call's size, or the last saved figure when none measured.

    **One expression for both tools and both servers.**  `AgentLoop.last_usage`
    is reset to zero when a turn opens, so a turn that has not completed a call
    yet — or one whose provider reported no usage — has no figure of its own.
    `fallback` is the conversation's last saved measurement, which is what the
    status bar shows until a call replaces it.  A decision that showed `0` there
    would be reading a context the conversation does not have.
    """
    if live is not None and live.last_usage.total_tokens:
        return live.last_usage.total_tokens
    return fallback


def opening_index(messages: Sequence[Message]) -> int | None:
    """The index of the message that opened the turn running, or `None`.

    **The last user message, because that is what a turn starts with.**  A
    message that arrives mid-turn is a harness tool pair and never a second
    user message, so the last user message is the current turn's opening.
    """
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "user":
            return index
    return None


def gate_ranked(
    ranked: Sequence[tuple[int, float | None]], minimum: float
) -> list[tuple[int, float | None]]:
    """Drop the ranked candidates whose *measured* similarity is below a floor.

    **A candidate with no number is exempt**, and that is the half worth stating:
    a fused score is a function of rank position and carries no magnitude to
    threshold, so a floor can only gate a similarity the store actually
    measured — and a turn found by the keyword leg alone has not been measured
    against anything.  An exact match is a stronger signal than a cosine
    neighbourhood, and "no number" is not evidence against it.
    """
    return [
        (turn_id, similarity)
        for turn_id, similarity in ranked
        if similarity is None or similarity >= minimum
    ]


def union_turns(base: Sequence[int], recalled: Sequence[int]) -> list[int]:
    """Kept and recalled, joined by id, in time order.

    Sorted and not concatenated: membership is the union and *order* is time,
    because the render order is chronological in every case — that is the
    restore contract and not a choice.  A set rather than a merge, so that a turn
    both kept and recalled appears once without anything having to notice.
    """
    return sorted(set(base) | set(recalled))
