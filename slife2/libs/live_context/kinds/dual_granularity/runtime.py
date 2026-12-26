"""The `dual_granularity` kind's flow: live state, agent-side turn helpers, store-side pipeline.

**The policy is pure arithmetic; this is everything else the kind does.**  One
object per kind, two halves in the same package (`slife2.libs.live_context.contract`
is the contract both halves answer):

* the **agent-side half** the turn servers call while a turn runs — the live
  state codec, the view (`present`/`live_id`), the automatic boundary and trim
  calls, and the harness tool bodies (`_context_rebuild`, `_context_compact`,
  `context_usage`);
* the **store-side half** the context plugin's RPC endpoints dispatch to —
  `restore`, the whole keep → recall → screen → render `rebuild` pipeline with
  its trace payload, the forced decision call's shaping, and the helper
  answers.

Everything here is what the shared code used to do for this one kind: the
rebuild body moved from `plugins/context/server.py`, the compaction apply from
`libs/turn/runtime.py`, and `turn_ids`/`hidden`/`compact_hold`/`rebuilt`/
`turn_opening` from the servers' `Loop`/`TaskTurn` fields into `DualLiveState`.
A definition selecting this kind behaves exactly as before.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, cast

from fastmcp.exceptions import ToolError

from slife2 import __version__
from slife2.helpers.clock import now
from slife2.helpers.threads import off_loop
from slife2.lab.trace import TRACE_VERSION
from slife2.libs.live_context.contract import (
    AgentContext,
    Applied,
    ContextTransport,
    DecisionCall,
    DecisionMaterial,
    DecisionTool,
    HelperArguments,
    HelperReply,
    Rebuilt,
    Restored,
    StoreServices,
    ToolRefusal,
    Unanswered,
    context_messages,
    gate_ranked,
    helper_fields,
    read_count,
    read_messages,
    read_turn_ids,
    selection_from_arguments,
    tool_for,
    union_turns,
)
from slife2.libs.live_context.kinds.dual_granularity import compact, decisions
from slife2.libs.live_context.kinds.dual_granularity import tools as dual_tools
from slife2.libs.live_context.kinds.dual_granularity.policy import (
    DualGranularityPolicy,
)
from slife2.libs.plugin.protocol import describe, unreadable
from slife2.libs.store.db import (
    MissingTurns,
    TurnStore,
    UnreadableTurns,
    _row_id,
    assistant_message,
    user_message,
)
from slife2.libs.store.textindex import EmptyQuery
from slife2.libs.turn.context import (
    context_usage,
    failure_text,
    messages_from_turns,
    normalise_ids,
)
from slife2.libs.turn.events import ContextRebuilt, ViewCompacted
from slife2.libs.turn.loop import AutoCall
from slife2.libs.turn.messages import Message
from slife2.libs.turn.tokens import estimate_message_tokens, estimate_turn_tokens

logger = logging.getLogger(__name__)


#: Policy parameters the replay recomputes from a recorded event.  Anything
#: outside this list shaped the live retrieval and is reported as inherited.
REPLAYED_SETTINGS: tuple[str, ...] = (
    "ceiling",
    "min_similarity",
    "rerank_min_score",
)
INHERITED_SETTINGS: tuple[str, ...] = ("keyword_weight", "recall_page_limit")


#: How much of a candidate a cross-encoder reads.  The turn's own exchange is
#: what relevance is judged on; a tool result would swamp it (results are
#: 56–99% of a turn's text) and the reranker's own context is shorter than a
#: long turn anyway.  The cut is bounded here rather than left to the endpoint:
#: the whole pool is one call, and a pool of long turns is slow and
#: rate-limited even when the model is free.
RERANK_DOC_CHARS = 2000


def _rerank_text(messages: list[dict[str, Any]]) -> str:
    """The exchange a cross-encoder judges: what was asked and what was answered.

    **Not the whole row.**  The vector leg reads the turn's reasoning because
    reasoning is the model's statement of what it is doing; a reranker is
    judging *relevance to a question*, and the question and the answer are the
    signal.  Tool results are 56–99% of a turn's text and would swamp the pair;
    they are what `turn_read` and the keyword leg are for.

    **The two halves keep their own room.**  The clip is a bound, not a summary:
    the whole pool is one call, and a pool of long turns is slow and
    rate-limited even when the model is free.  Clipping the *joined* text would
    let a long question erase the answer, though — the pair is the signal, and
    half a pair is not — so each half is clipped to its own share.
    """
    question, answer = user_message(messages), assistant_message(messages)
    if question and answer:
        share = (RERANK_DOC_CHARS - len("\n\n")) // 2
        return "\n\n".join([question[:share], answer[:share]])
    only = question or answer
    return only[:RERANK_DOC_CHARS]


@dataclass
class DualLiveState:
    """The dual kind's in-memory live state for one conversation (or task clone).

    `turn_ids` is the persisted part — the turns the conversation is made of, in
    order; `hidden`, `compact_hold`, `rebuilt` and `turn_opening` are the
    turn-scoped working fields the server used to hold on its `Loop`/`TaskTurn`.
    """

    #: The saved turns the live context is made of, in order.  Persisted as
    #: `{"turn_ids": [...]}` under `context.state`.
    turn_ids: list[int] = field(default_factory=list)
    #: The live ids this turn's compaction has hidden from its own later model
    #: calls.  Turn-scoped, never persisted: the loop's list, the saved row and
    #: the store's live context are the full conversation.
    hidden: set[str] = field(default_factory=set)
    #: Whether this turn's automatic compaction has stopped asking (the
    #: selector kept everything or failed).
    compact_hold: bool = False
    #: Whether the turn's one automatic `_context_rebuild` has been tried.
    rebuilt: bool = False
    #: The index in the host's list where the running turn's opening sits.
    turn_opening: int = 0



def _turns_from_kept(raw: Any) -> list[int] | None:
    """The unique saved turn ids a list of `T.N` message addresses belongs to."""
    if not isinstance(raw, list):
        return None
    turns: list[int] = []
    for mid in raw:
        if not isinstance(mid, str):
            return None
        turn, dot, index = mid.partition(".")
        if not dot or not turn.isdigit() or not index.isdigit():
            return None
        turn_id = int(turn)
        if turn_id not in turns:
            turns.append(turn_id)
    return turns

class DualRuntime:
    """The `dual_granularity` flow — the kind's agent-side and store-side halves.

    Constructed with the selected definition (`registry.kind_runtime(policy)`),
    so its settings, name and tool descriptors are that definition's.
    """

    def __init__(self, policy: DualGranularityPolicy) -> None:
        self.policy = policy

    # ── live state: codec and view ──────────────────────────────────────

    def fresh_state(self) -> DualLiveState:
        """A brand-new conversation's live state: no turns."""
        return DualLiveState()

    def initial_state(
        self, turn_ids: Sequence[int], messages: Mapping[int, Sequence[Any]]
    ) -> DualLiveState:
        """The live state selecting those saved turns; the eval lane's starting context."""
        return DualLiveState(turn_ids=normalise_ids(turn_ids))

    def encode_state(self, state: DualLiveState) -> dict[str, Any]:
        """The persisted payload: the kind stamp around `{"turn_ids": [...]}`.

        The store is policy-transparent, so the payload carries the writing
        kind beside its state; the order of `turn_ids` is the content.
        """
        return {
            "kind": self.policy.kind,
            "state": {"turn_ids": [int(turn_id) for turn_id in state.turn_ids]},
        }

    def decode_state(self, payload: Any) -> DualLiveState:
        """The live state a stored payload describes.

        Accepts this kind's `{"turn_ids": [...]}` state (kind-stamped or bare,
        and the pre-stamp bare turn-id list), and `message_granularity`'s
        `{"kept": [...]}` message addresses as the turns they belong to, so
        switching `live_context.policy` on an existing conversation carries
        its turns across.

        **A damaged state is refused rather than coerced.**  A value that is
        not whole ints would otherwise silently add turns nobody chose; `bool`
        is excluded (`true` would become turn 1), floats truncate, and a
        mapping iterates its keys.  An integer past SQLite's signed 64-bit
        range names no row that can exist: it is dropped and counted, the
        registered answer for an unaddressable id.
        """
        if payload is None:
            return DualLiveState()
        if isinstance(payload, Mapping) and (
            "kind" in payload or "state" in payload
        ):
            if set(payload) != {"kind", "state"}:
                raise ValueError(
                    f"a stored live state envelope holds kind and state, not "
                    f"{sorted(str(key) for key in payload)}"
                )
            kind = payload.get("kind")
            if not isinstance(kind, str) or not kind:
                raise ValueError(
                    f"a stored live state envelope needs a policy kind, not {kind!r}"
                )
            if kind not in ("dual_granularity", "message_granularity"):
                raise ValueError(
                    f"this conversation's live state names an unknown policy "
                    f"kind {kind!r}; known kinds: dual_granularity, "
                    f"message_granularity"
                )
            payload = payload.get("state")
        if isinstance(payload, Mapping) and set(payload) == {"kept"}:
            turns = _turns_from_kept(payload.get("kept"))
            if turns is None:
                raise ValueError(
                    f"a stored value did not read as message ids: live state "
                    f"kept ({payload.get('kept')!r})"
                )
            return DualLiveState(turn_ids=turns)
        if isinstance(payload, list):
            raw: Any = payload
        elif isinstance(payload, Mapping):
            extra = set(payload) - {"turn_ids"}
            if extra:
                names = ", ".join(sorted(str(name) for name in extra))
                raise ValueError(
                    f"a stored live state holds only turn_ids, and also held {names}"
                )
            raw = payload.get("turn_ids")
        else:
            raise ValueError(
                f"a stored live state is one object holding turn_ids, not "
                f"{payload!r}"
            )
        if not isinstance(raw, list) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in raw
        ):
            raise ValueError(
                f"a stored value did not read as turn ids: live state turn_ids "
                f"({raw!r})"
            )
        bindable = [value for value in raw if _row_id(value) is not None]
        if len(bindable) != len(raw):
            logger.warning(
                "%d of %d live-context id(s) are outside SQLite's integer range "
                "and were dropped: %s",
                len(raw) - len(bindable),
                len(raw),
                [value for value in raw if _row_id(value) is None],
            )
        return DualLiveState(turn_ids=normalise_ids(bindable))

    def new_turn(self, state: DualLiveState) -> None:
        """A new turn's view starts whole; its rebuild attempt has not been made."""
        state.hidden.clear()
        state.compact_hold = False
        state.rebuilt = False

    def on_turn_saved(
        self, state: DualLiveState, turn_id: int, messages: Sequence[Any]
    ) -> None:
        """A saved turn joins the live context: its id is appended in order."""
        state.turn_ids.append(int(turn_id))

    def opening(self, state: DualLiveState) -> int:
        """Where the running turn's opening sits in the host's list."""
        return state.turn_opening

    def set_opening(self, state: DualLiveState, index: int) -> None:
        """Move the running turn's opening index."""
        state.turn_opening = int(index)

    def state_turns(self, state: DualLiveState) -> list[int]:
        """The saved turns the live state is made of."""
        return list(state.turn_ids)

    def present(
        self, messages: Sequence[Message], state: DualLiveState
    ) -> list[Message]:
        """The annotated view: the conversation minus this turn's hidden ids."""
        return compact.view(messages, state.hidden)

    def live_id(self, messages: Sequence[Message], index: int) -> str:
        """The live id the view annotates and a selection names."""
        return compact.live_id(messages, index)

    # ── agent side: restore and the decision helpers ────────────────────

    async def restore(
        self,
        transport: ContextTransport,
        identity: tuple[str, str],
        messages: Sequence[Message],
    ) -> Restored:
        """Put a conversation back on the context it had when it last stopped.

        Called once, when the loop is built.  The answer replaces the list
        wholesale, because a context half this runtime's and half the store's is
        not a context either of them knows — and the *caller* does the
        replacing, because the list is the caller's.

        **Every half of the answer is read strictly.**  `messages` and
        `turn_ids` are one context, so an answer carrying messages and no ids
        is a list whose turns nothing can name; `turns` is part of the same
        answer's shape, written even when it is empty, and a hole there is
        another build.  Reading any of them as absent would make an unreadable
        answer indistinguishable from a decision (SDD Appendix C).
        """
        payload = await transport.context_tool(
            "restore",
            {
                "agent": identity[0],
                "subagent": identity[1],
                "messages": [message.to_wire() for message in messages],
            },
        )
        restored = read_messages(payload)
        turn_ids = read_turn_ids(payload)
        turns = payload.get("turns")
        if not isinstance(turns, list):
            raise unreadable("the context store", "return the stored turns", payload)
        # **A conversation is not built on a hole.**  The store reports a row
        # with no turn, or a turn whose body cannot be read, rather than
        # dropping it or reading it as empty; the live context refuses both.
        missing = payload.get("missing") or []
        unreadable_rows = payload.get("unreadable") or []
        if not isinstance(missing, list) or not isinstance(unreadable_rows, list):
            raise unreadable(
                "the context store", "report the restore's damage", payload
            )
        if missing or unreadable_rows:
            raise RuntimeError(
                "the stored conversation cannot be restored: "
                + (
                    f"turn(s) {missing} in the live context have no row; "
                    if missing
                    else ""
                )
                + (
                    f"the stored body of turn(s) {unreadable_rows} cannot be read; "
                    if unreadable_rows
                    else ""
                )
                + "repair the turn store (restore a backup, or delete it and "
                "start afresh)"
            )
        # **The status bar's figure, taken from the turn it restored.**
        context_tokens = 0
        if turns:
            last = turns[-1]
            if isinstance(last, dict):
                found = last.get("context_tokens")
                if isinstance(found, int) and not isinstance(found, bool):
                    context_tokens = found
        return Restored(
            messages=restored,
            state=DualLiveState(turn_ids=turn_ids),
            context_tokens=context_tokens,
        )

    async def rebuild_helper(
        self,
        transport: ContextTransport,
        identity: tuple[str, str],
        messages: Sequence[Message],
        model: str,
        *,
        context_tokens: int = 0,
        prompt_window: int = 0,
    ) -> HelperReply:
        """Ask the policy's `select` helper for its tool's raw arguments.

        **The argument-assembly half of the automatic rebuild.**  The agent
        server's boundary calls this, then calls `_context_rebuild` with what
        it returned; that call carries the decision's arguments from the start,
        so the pair is never an empty call.  No store is read and nothing is
        written here.

        **The conversation goes as the agent holds it.**  The context plugin
        shapes the decision model's one-shot input (text only, no past
        trajectories); the pairs every turn leaves in the conversation are
        untouched here and in the record.
        """
        select = tool_for(self.policy, "select")
        return await transport.helper_reply(
            select.helper,
            helper_fields(
                identity,
                context_messages(messages),
                model,
                context_tokens,
                prompt_window,
            ),
        )

    async def rebuild_arguments(
        self,
        transport: ContextTransport,
        identity: tuple[str, str],
        messages: Sequence[Message],
        model: str,
        *,
        context_tokens: int = 0,
        prompt_window: int = 0,
    ) -> HelperArguments:
        """The first boundary's `select` tool arguments — asked once.

        **The helper assembles the arguments; the tool checks them.**  What the
        model returned is mapped to the tool's own argument names and passed on
        as it came: an answer in another shape, a missing half or a stringified
        array is the tool's error result when it executes, not a failure of
        this assembly step.  When the helper's model call itself failed, the
        result carries the failure sentence the loop writes into the pair, and
        the tool is not executed.

        **One rule for the agent, its subagents and an agent task.**  A payload
        this build cannot read is not a provider failure — it is a context store
        from another build, and it fails the turn (`UnreadableAnswer`, SDD
        Appendix C).
        """
        reply = await self.rebuild_helper(
            transport,
            identity,
            messages,
            model,
            context_tokens=context_tokens,
            prompt_window=prompt_window,
        )
        return _assembled(
            reply,
            "keep",
            ("keep", "recall"),
            "nothing was rebuilt, and the context in hand is kept",
        )

    async def compact_helper(
        self,
        transport: ContextTransport,
        identity: tuple[str, str],
        messages: Sequence[Message],
        selectable: list[str],
        model: str,
        *,
        context_tokens: int = 0,
        prompt_window: int = 0,
    ) -> HelperReply:
        """Ask the policy's `trim` helper for its tool's raw arguments.

        **The argument-assembly half of the automatic compaction.**  The model
        reaches compaction through `_context_compact`, and the harness asks here
        before its own call.  The answer is the forced tool's raw argument
        text, not a parsed list: `_context_compact` (here, `compact_context`)
        checks it.  Only the payload's own shapes are refused — `arguments` that
        is neither text nor a mapping, or a failure that is not text — as a
        build this one cannot read (`slife2.libs.plugin.protocol.unreadable`).

        The ids are the *live view's* ids — the `[MESSAGE:{"id": …}]` the caller
        wrote onto each message, not positions: hiding one message does not
        renumber the rest, and the same id addresses the same message across the
        turn.
        """
        trim = tool_for(self.policy, "trim")
        return await transport.helper_reply(
            trim.helper,
            helper_fields(
                identity,
                [message.to_wire() for message in messages],
                model,
                context_tokens,
                prompt_window,
                selectable=list(selectable),
            ),
        )

    async def compact_arguments(
        self,
        transport: ContextTransport,
        identity: tuple[str, str],
        view: Sequence[Message],
        selectable: list[str],
        model: str,
        *,
        context_tokens: int = 0,
        prompt_window: int = 0,
    ) -> HelperArguments:
        """The automatic `trim` tool arguments — asked once.

        **The helper assembles the arguments; the tool checks them**, for
        `rebuild_arguments`' reason: what the model returned is passed on as it
        came, and a selection the view cannot use is the tool's error result.
        When the helper's model call itself failed, the result carries the
        failure sentence the loop writes into the pair, and the tool is not
        executed.

        `view` is the projection the caller built with the policy's
        `compact_due`, and `selectable` is its candidate set — the ids the
        selector may name.
        """
        reply = await self.compact_helper(
            transport,
            identity,
            view,
            selectable,
            model,
            context_tokens=context_tokens,
            prompt_window=prompt_window,
        )
        return _assembled(
            reply,
            "compact",
            ("compact",),
            "nothing was compacted, and the turn continues on its full view",
        )

    # ── agent side: the turn boundary ───────────────────────────────────

    async def boundary_call(self, ctx: AgentContext) -> AutoCall | None:
        """The once-per-turn `_context_rebuild` call, or `None` when not due.

        **The decision is asked here, before the call**, so the pair the loop
        writes carries its selection from the start rather than starting empty
        and being rewritten.  A hub that does not advertise the tool is a build
        that predates it; the turn then runs on the context it has instead of
        writing an error pair at every boundary, and the attempt is not repeated
        (`rebuilt` is set before the declaration is read).
        """
        if ctx.state.rebuilt or ctx.live is None:
            return None
        ctx.state.rebuilt = True
        select = tool_for(ctx.policy, "select")
        if not ctx.live.declares(select.name):
            return None
        selection = await self.rebuild_arguments(
            ctx.transport,
            ctx.identity,
            ctx.messages,
            ctx.model,
            context_tokens=ctx.context_tokens,
            prompt_window=ctx.prompt_window,
        )
        return AutoCall(
            select.name,
            arguments=selection.arguments,
            failure=selection.failure,
        )

    async def trim_call(self, ctx: AgentContext) -> AutoCall | None:
        """The `_context_compact` call when the threshold is due, or `None`.

        **One threshold rule and one decision call for both servers** — a task
        runs one turn and has no next turn to recover on, so the same rule is
        what keeps it alive.  The guard on the tool being declared keeps a hub
        from a build that predates it from paying a decision call at every
        boundary.
        """
        trim = tool_for(ctx.policy, "trim")
        asked = (
            ctx.policy.compact_due(
                ctx.messages,
                ctx.state.hidden,
                last_tokens=ctx.live.last_usage.total_tokens,
                prompt_window=ctx.prompt_window,
                compact_at=ctx.policy.settings.compact_at,
                held=ctx.state.compact_hold,
            )
            if ctx.live is not None and ctx.live.declares(trim.name)
            else None
        )
        if asked is None:
            return None
        shown, selectable = asked
        selection = await self.compact_arguments(
            ctx.transport,
            ctx.identity,
            shown,
            selectable,
            ctx.model,
            context_tokens=ctx.context_tokens,
            prompt_window=ctx.prompt_window,
        )
        if selection.failure:
            # **A failed assembly is a decision about the whole view**, like a
            # keep-all: without this the threshold stays crossed and every
            # later boundary would pay the same failing model call again.
            ctx.state.compact_hold = True
        return AutoCall(
            trim.name, arguments=selection.arguments, failure=selection.failure
        )

    # ── agent side: the harness tool bodies ─────────────────────────────

    async def apply_tool(
        self, ctx: AgentContext, name: str, arguments: Mapping[str, Any]
    ) -> str:
        """Apply one of this kind's harness tools and answer its report."""
        by_name = {tool.name: tool for tool in ctx.policy.tools()}
        tool = by_name.get(name)
        if tool is None:
            raise KeyError(f"the {ctx.policy.kind!r} policy owns no tool {name!r}")
        if tool.role == "select":
            return await self._apply_select(ctx, arguments)
        if tool.role == "trim":
            return await self._apply_trim(ctx, arguments)
        if tool.role == "usage":
            return self._apply_usage(ctx)
        raise KeyError(f"the {ctx.policy.kind!r} policy's {tool.role!r} tool has no body")

    async def _apply_select(
        self, ctx: AgentContext, arguments: Mapping[str, Any]
    ) -> str:
        """`_context_rebuild`: apply a selection to the live context."""
        noun = "turn" if ctx.recorded else "task"
        if compact.opening(ctx.messages) is None:
            return f"This {noun} has no opening message; nothing to rebuild."
        had_hidden = bool(ctx.state.hidden)
        try:
            applied = await self.apply_rebuild(
                ctx,
                publish=ctx.publish,
                keep=arguments.get("keep"),
                recall=arguments.get("recall"),
            )
        except ValueError as exc:
            raise ToolRefusal(str(exc)) from None
        if applied is None:
            return f"This {noun} has no opening message; nothing to rebuild."
        rebuilt = applied.rebuilt
        if (rebuilt.changed or had_hidden) and ctx.live is not None:
            # **The view the turn now runs on**, for a display following the
            # model's live context.  A no-op selection still resets a
            # compaction's projection, so a cleared view is a change too.
            ctx.live.view_changed(ContextRebuilt(tuple(ctx.state.turn_ids)))
        ctx.logger.info(
            "context_rebuilt %s changed=%s kept=%d in_hand=%d outside=%d "
            "recalled=%d rerank=%s screen=%s decision=%s",
            ctx.subject or describe(ctx.identity),
            rebuilt.changed,
            rebuilt.kept,
            rebuilt.in_hand,
            rebuilt.outside,
            rebuilt.recalled,
            rebuilt.rerank or "-",
            rebuilt.screen or "-",
            rebuilt.decision or "-",
        )
        return applied.text

    async def _apply_trim(self, ctx: AgentContext, arguments: Mapping[str, Any]) -> str:
        """`_context_compact`: hide a selection from the running turn's view."""
        selection = arguments.get("compact")
        if ctx.recorded and compact.opening(ctx.messages) is None:
            return "This turn has no opening message; nothing to compact."
        if selection is None:
            raise ToolRefusal(compact.NO_SELECTION)
        if isinstance(selection, str):
            ctx.state.compact_hold = True
            raise ToolRefusal(compact.unreadable_selection(selection))
        result = await self.compact_context(ctx, selection=selection)
        if result.refused:
            ctx.state.compact_hold = True
            raise ToolRefusal(result.refused)
        ctx.state.compact_hold = result.dropped == 0 or bool(result.decision)
        result = replace(
            result,
            tokens=ctx.policy.compact_usage(
                ctx.messages, ctx.state.hidden, ctx.prompt_window
            ),
        )
        if result.dropped and ctx.live is not None:
            # **The whole hidden set**, for a display following the model's
            # live view; a selection that dropped nothing changed nothing.
            ctx.live.view_changed(ViewCompacted(tuple(sorted(ctx.state.hidden))))
        ctx.logger.info(
            "context_compact %s seen=%d dropped=%d held=%d decision=%s hold=%s",
            ctx.subject or describe(ctx.identity),
            result.seen,
            result.dropped,
            len(result.held),
            result.decision or "ok",
            ctx.state.compact_hold,
        )
        return compact.report(result, recorded=ctx.recorded)

    def _apply_usage(self, ctx: AgentContext) -> str:
        """`context_usage`: the last measured call and the compaction threshold."""
        last = ctx.live.last_usage.total_tokens if ctx.live is not None else 0
        return compact.usage_report(
            last,
            ctx.prompt_window,
            compact_at=ctx.policy.settings.compact_at,
        )

    async def apply_rebuild(
        self,
        ctx: AgentContext,
        *,
        publish: bool,
        keep: Any,
        recall: Any,
    ) -> Applied | None:
        """The shared body of `_context_rebuild`; `None` for a view with no opening.

        **`keep` and `recall` are the decision's two halves**, parsed by
        `rebuild_selection` here because both servers must refuse the same
        shapes.  The list the view is made of moves in place, the opening's new
        index is stored in the live state, and the compaction view starts over —
        a history edit is the moment a per-turn projection ends.
        """
        if compact.opening(ctx.messages) is None:
            return None
        selection = decisions.rebuild_selection(keep, recall)
        rebuilt = await self.rebuild(ctx, publish=publish, selection=selection)
        # **The prefix moves; the suffix does not.**  `carried` is everything
        # from the opening on, and the rebuilt list's `covered` is where the
        # same suffix begins in the new list — the opening's new index.
        ctx.messages[:] = rebuilt.messages
        ctx.state.turn_ids = list(rebuilt.state.turn_ids)
        ctx.state.hidden.clear()
        ctx.state.compact_hold = False
        ctx.state.turn_opening = rebuilt.covered
        return Applied(
            rebuilt=rebuilt,
            opening=rebuilt.covered,
            text=_rebuild_answer(ctx.messages, rebuilt, ctx.prompt_window),
        )

    async def rebuild(
        self,
        ctx: AgentContext,
        *,
        publish: bool | None = None,
        selection: Any = None,
    ) -> Rebuilt:
        """Decide what this turn runs on: keep ∪ recall.

        **Called after the turn's message is in the list** — at the first
        boundary, or mid-turn after a cut-in — so there is no prompt to pass
        beside it: the conversation is the input, and the current turn is the
        `carried` tail.

        **`publish=False` is the clone an agent task runs on.**  The decision is
        that turn's own and is not written back: a task records nothing, so its
        context selection must not move the conversation it stands in for.  The
        store is not asked for its list and nothing is written.

        **All of the answer is read before the caller adopts any of it.**  An
        answer that replaced the list but omitted the counts would report
        `keep in hand 0/0, recalled 0/0, final keep 0` — a decision nobody made;
        a rerank status and the reason no decision was made are part of the same
        shape, and an unrecognised one still reaches the window, which is where
        its words live.
        """
        opening = compact.opening(ctx.messages)
        carried = len(ctx.messages) - opening if opening is not None else 0
        arguments: dict[str, Any] = {
            "agent": ctx.identity[0],
            "subagent": ctx.identity[1],
            "messages": context_messages(ctx.messages),
            # The caller's live state payload: what the conversation is made of.
            "state": self.encode_state(ctx.state),
            "model": ctx.model,
            "carried": carried,
            "publish": ctx.publish if publish is None else publish,
            "context_tokens": ctx.context_tokens,
            "prompt_window": ctx.prompt_window,
            # `None` is the decision ("choose for me"); a mapping is the
            # selection the caller already made (the model's own tool call).
            "selection": selection,
        }
        payload = await ctx.transport.context_tool("rebuild", arguments)
        rebuilt = read_messages(payload)
        rebuilt_ids = read_turn_ids(payload)
        changed = payload.get("changed")
        if not isinstance(changed, bool):
            raise unreadable(
                "the context store", "report whether the context changed", payload
            )
        kept = read_count(payload, "kept")
        in_hand = read_count(payload, "in_hand")
        outside = read_count(payload, "outside")
        recalled = read_count(payload, "recalled")
        keep_in_hand = read_count(payload, "keep_in_hand")
        recalled_pool = read_count(payload, "recalled_pool")
        rerank = payload.get("rerank")
        if not isinstance(rerank, str):
            raise unreadable(
                "the context store", "report the recall's rerank status", payload
            )
        decision = payload.get("decision")
        if not isinstance(decision, str):
            raise unreadable(
                "the context store", "report the decision's status", payload
            )
        reason = payload.get("reason")
        if not isinstance(reason, str):
            raise unreadable(
                "the context store", "report which no-op it chose", payload
            )
        screen = payload.get("screen", "")
        if not isinstance(screen, str):
            raise unreadable(
                "the context store", "report the recall screen's status", payload
            )
        headroom = payload.get("headroom", "")
        if not isinstance(headroom, str):
            raise unreadable(
                "the context store", "report the recall's headroom", payload
            )
        over_budget = payload.get("over_budget", [])
        if not isinstance(over_budget, list) or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in over_budget
        ):
            raise unreadable(
                "the context store", "report the turns over the budget", payload
            )
        return Rebuilt(
            messages=rebuilt,
            state=DualLiveState(turn_ids=rebuilt_ids),
            covered=len(rebuilt) - carried,
            changed=changed,
            kept=kept,
            in_hand=in_hand,
            outside=outside,
            recalled=recalled,
            keep_in_hand=keep_in_hand,
            recalled_pool=recalled_pool,
            rerank=rerank,
            decision=decision,
            reason=reason,
            screen=screen,
            headroom=headroom,
            over_budget=tuple(over_budget),
        )

    # ── agent side: the live compaction ─────────────────────────────────

    async def compact_context(
        self, ctx: AgentContext, selection: Any = None
    ) -> compact.Compacted:
        """Run one live compaction over a selection, hiding what it names.

        **The selection is the caller's; the harness only checks it.**  Both
        servers ask the helper before the call and pass its answer here (a
        failed assembly is the pair the loop writes instead, `compact_arguments`).
        A direct caller may pass `None`, and then the selector is asked here —
        the same seam the context plugin's `rebuild` keeps for a caller that has
        no selection of its own.

        **A selection is read before it is applied, and the policy's rule after
        that.**  The model's own call writes the same `compact` list the
        selector writes, so it is read by the same parser (`parse_live`); a value
        of another shape is a refusal the model can correct, not a list to guess
        at.  An id the view did not offer is refused whole rather than filtered
        out, because the rest would be a selection the model did not make.  The
        selected messages the policy hides are its compaction rule
        (`policy.compact_apply`): the shipped kind keeps a tool exchange named
        in part whole and applies the rest of the selection.  The kept groups are
        reported in `Compacted.held`.
        """
        view = ctx.policy.compact_view(ctx.messages, ctx.state.hidden)
        candidates = ctx.policy.compact_selectable(view)
        if not candidates:
            return compact.Compacted(seen=len(view), dropped=0)
        if selection is None:
            reply = await self.compact_helper(
                ctx.transport,
                ctx.identity,
                view,
                candidates,
                ctx.model,
                context_tokens=ctx.context_tokens,
                prompt_window=ctx.prompt_window,
            )
            if reply.failure:
                return compact.Compacted(
                    seen=len(view), dropped=0, decision=reply.failure
                )
            selection = _compact_value(reply.arguments)
        drop, refusal = decisions.parse_live(
            json.dumps({"compact": selection}, ensure_ascii=False)
        )
        if drop is None:
            return compact.Compacted(
                seen=len(view),
                dropped=0,
                refused=f"the selection could not be read: {refusal}",
            )
        unknown = ctx.policy.compact_unknown(candidates, drop, ctx.state.hidden)
        if unknown:
            return compact.Compacted(
                seen=len(view),
                dropped=0,
                refused=(
                    "the selection named "
                    + ", ".join(repr(mid) for mid in unknown)
                    + ", which this turn's view does not offer — the system "
                    "prompt, every turn's opening message and a historical "
                    "turn's closing assistant message are fixed, and every "
                    "other id is one its [MESSAGE:…] annotation shows (in a "
                    "tool result or a thinking), or the assistant message of a "
                    "tool exchange that carries none"
                ),
            )
        applied, held = ctx.policy.compact_apply(view, ctx.state.hidden, drop)
        ctx.state.hidden.update(applied)
        return compact.Compacted(seen=len(view), dropped=len(applied), held=held)

    async def apply_compaction(
        self, ctx: AgentContext, *, selection: Any
    ) -> compact.Compacted:
        """The shared body of `_context_compact`: refuse, apply, and hold the pass.

        **The arguments are the selection, and a call must carry one.**  The
        servers word the refusal in their own exception type; `compact.Refusal`
        is how this hands over the sentence without importing either.  A string
        is a malformed selection and is a decision about the whole view, so it
        stops the automatic pass; a decision to keep everything stops it for the
        same reason — re-asking would pay for an answer already given — and a
        drop leaves it live.

        **The returned figure is the view this leaves**, estimated after the
        hiding, not the last call's measurement.
        """
        if selection is None:
            raise compact.Refusal(compact.NO_SELECTION)
        if isinstance(selection, str):
            ctx.state.compact_hold = True
            raise compact.Refusal(compact.unreadable_selection(selection))
        result = await self.compact_context(ctx, selection=selection)
        if result.refused:
            ctx.state.compact_hold = True
            raise compact.Refusal(result.refused)
        ctx.state.compact_hold = result.dropped == 0 or bool(result.decision)
        return replace(
            result,
            tokens=ctx.policy.compact_usage(
                ctx.messages, ctx.state.hidden, ctx.prompt_window
            ),
        )

    # ── decision call shaping ───────────────────────────────────────────

    def decision_call(self, role: str, material: DecisionMaterial) -> DecisionCall:
        """The forced decision call for *role*, shaped as this kind asks it.

        **The decision is one-shot and reads no past trajectory.**  The
        turn-keeping decisions (`select`, `screen`) get the conversation's text
        only (`decisions.conversation_text`): the system prompt, people's
        messages and the model's own answers, never a tool call, result or
        reasoning trace.  The live selector (`trim`) needs the numbered view it
        elects from, so its tool exchanges stay — only past decision pairs are
        dropped (`decisions.without_decision_pairs`).  The caller's list is
        never changed.
        """
        usage = material.usage
        if role == "select":
            tool = tool_for(self.policy, "select")
            return DecisionCall(
                messages=[
                    *decisions.conversation_text(material.messages),
                    {
                        "role": "system",
                        "content": decisions.decision_instruction(usage, tool.name),
                    },
                ],
                tool=DecisionTool(tool.name, tool.description, tool.schema),
                kind="decision",
            )
        if role == "trim":
            tool = tool_for(self.policy, "trim")
            return DecisionCall(
                messages=[
                    *decisions.without_decision_pairs(material.messages),
                    {
                        "role": "system",
                        "content": decisions.decision_instruction(usage, tool.name),
                    },
                ],
                tool=DecisionTool(
                    tool.name, tool.description, self.policy.compact_schema()
                ),
                kind="compactor",
            )
        if role == "screen":
            return DecisionCall(
                messages=[
                    *decisions.conversation_text(material.messages),
                    {
                        "role": "system",
                        "content": decisions.decision_instruction(
                            "", dual_tools.RECALL_SCREEN
                        ),
                    },
                ],
                tool=DecisionTool(
                    dual_tools.RECALL_SCREEN,
                    dual_tools.RECALL_SCREEN_TEXT,
                    decisions.SCREEN_REPLY,
                ),
                kind="screen",
            )
        raise KeyError(f"the dual_granularity policy has no {role!r} decision call")

    # ── store side: restore ─────────────────────────────────────────────

    async def store_restore(
        self,
        services: StoreServices,
        stored: Any | None,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """The `restore` RPC's answer: the stored list replayed verbatim."""
        if stored is None:
            return _empty_restore(messages)
        try:
            turn_ids = self.decode_state(stored).turn_ids
        except ValueError as exc:
            raise _tool_error(str(exc)) from None
        if not turn_ids:
            return _empty_restore(messages)
        rows, missing = await off_loop(_rows, services.store, turn_ids)
        unreadable_rows = _damaged(rows)
        readable = [row for row in rows if not bool(row.get("unreadable"))]
        rebuilt = self.policy.render(readable, head=_head(messages))
        restored = [int(row["turn_id"]) for row in readable]
        services.logger.info(
            "restored %d turn(s) for %s",
            len(restored),
            describe((services.agent, services.subagent)),
        )
        if missing or unreadable_rows:
            services.logger.error(
                "restore_damaged agent=%s missing=%s unreadable=%s",
                describe((services.agent, services.subagent)),
                missing,
                unreadable_rows,
            )
        return {
            "messages": rebuilt,
            "turn_ids": restored,
            "turns": rows,
            "missing": missing,
            "unreadable": unreadable_rows,
        }

    # ── store side: helper endpoints ────────────────────────────────────

    async def store_helper(
        self,
        services: StoreServices,
        role: str,
        messages: list[dict[str, Any]],
        selectable: list[str] | None,
    ) -> dict[str, Any]:
        """One helper endpoint's answer: the forced call's raw arguments or its failure."""
        usage, _used = context_usage(services.context_tokens, services.prompt_window)
        if role == "select":
            material = DecisionMaterial(messages=messages, usage=usage)
            subject, who, seam = "recall_decision", "decision", services.ask
        elif role == "trim":
            material = DecisionMaterial(
                messages=messages, selectable=list(selectable or []), usage=usage
            )
            subject, who, seam = "live_selector", "selector", services.select
        else:
            raise KeyError(f"the dual_granularity policy has no {role!r} helper")
        return await _helper_answer(
            services.logger,
            subject,
            who,
            lambda: seam(
                services.agent,
                services.subagent,
                services.model,
                material,
                usage=usage,
            ),
        )

    # ── the offline replay ──────────────────────────────────────────────

    def replay_event(
        self,
        event: Mapping[str, Any],
        store: Any,
        *,
        ceiling: float | None = None,
        relevant: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Put one recorded RPC event through this policy under *ceiling*.

        **The decision and the pool are the event's; the arithmetic is the
        policy's.**  Cost, budget, the score floors, the fit and the render are
        recomputed from the stored rows — the same rows the live rebuild
        rendered — so a policy change is the only difference.  The event's own
        shape is the dual kind's trace payload (`base`, `recall` with its
        funnel, `pre_screen`, `head_tokens`, `carried_tokens`).
        """
        policy = self.policy
        base = [int(turn_id) for turn_id in event.get("base") or []]
        recall = event.get("recall")
        recorded_order = [
            int(turn_id) for turn_id in (recall or {}).get("order") or []
        ]
        question = bool((recall or {}).get("question"))
        funnel = _funnel_ids(recall) if recall is not None else []
        wanted = list(dict.fromkeys([*base, *recorded_order, *funnel]))
        records, missing = store.fetch_turns(wanted) if wanted else ([], [])
        if missing:
            raise ValueError(f"turn(s) {missing} are not in the turn store")
        by_id = {int(record.turn_id): record for record in records}
        unreadable = [turn_id for turn_id in wanted if by_id[turn_id].body_unreadable]
        if unreadable:
            raise ValueError(f"turn(s) {unreadable} have an unreadable body")
        costs = {
            turn_id: policy.turn_cost(by_id[turn_id].messages) for turn_id in wanted
        }
        base_cost = sum(costs.get(turn_id, 0) for turn_id in base)
        prompt_window = int(event.get("prompt_window") or 0)
        ceiling_now = float(ceiling if ceiling is not None else policy.settings.ceiling)

        kept: list[int] = []
        over_budget: list[int] = []
        headroom = ""
        budget = 0
        inherited: tuple[str, ...] = ()
        mismatches: tuple[str, ...] = ()
        pool_missing = False
        if recall is not None:
            budget = policy.recall_budget(
                prompt_window=prompt_window, base_cost=base_cost, ceiling=ceiling_now
            )
            if budget <= 0:
                headroom = "none"
            elif str(recall.get("status") or "") == "no_headroom":
                pool_missing = True
            else:
                order = _replayed_order(recall, policy)
                if order:
                    kept = policy.fit(order, costs, budget, question=question)
                    kept_set = set(kept)
                    over_budget = [
                        turn_id for turn_id in order if turn_id not in kept_set
                    ]
            recorded_settings = event.get("settings") or {}
            inherited = INHERITED_SETTINGS
            own = asdict(policy.settings)
            mismatches = tuple(
                name
                for name in INHERITED_SETTINGS
                if name in recorded_settings
                and recorded_settings[name] != own.get(name)
            )

        target = union_turns(base, kept)
        rows = [by_id[turn_id].to_wire() for turn_id in target if turn_id in by_id]
        if len(rows) != len(target):
            raise ValueError(
                f"turn(s) {set(target) - set(by_id)} are not in the turn store"
            )
        rendered = policy.render(rows, head=None)
        tokens = (
            estimate_turn_tokens(rendered)
            + int(event.get("head_tokens") or 0)
            + int(event.get("carried_tokens") or 0)
        )
        recorded = event.get("pre_screen")
        return {
            "policy": policy.name,
            "ceiling": ceiling_now,
            "base_cost": base_cost,
            "budget": budget,
            "headroom": headroom,
            "kept": kept,
            "over_budget": over_budget,
            "target": target,
            "rendered_tokens": tokens,
            "prompt_window": prompt_window,
            "matches_recorded": (
                not pool_missing
                and isinstance(recorded, list)
                and [int(turn_id) for turn_id in recorded] == target
            ),
            "recorded_tokens": int((event.get("rendered") or {}).get("tokens") or 0),
            "inherited": inherited,
            "mismatches": mismatches,
            "relevant": tuple(int(turn_id) for turn_id in relevant),
            "pool_missing": pool_missing,
        }

    async def store_trim(
        self,
        services: StoreServices,
        messages: list[dict[str, Any]],
        state: Any,
        hidden: list[str],
        carried: int = 0,
    ) -> dict[str, Any]:
        """The dual kind has no direct trim RPC: its trim is applied agent-side."""
        raise RuntimeError(
            "dual_granularity decides a trim through its helper and applies it "
            "in the turn server; it has no direct trim RPC"
        )

    # ── store side: the rebuild pipeline ────────────────────────────────

    async def store_rebuild(
        self,
        services: StoreServices,
        messages: list[dict[str, Any]],
        state: Any,
        carried: int,
        publish: bool,
        selection: Any,
    ) -> dict[str, Any]:
        """Decide what this turn runs on: keep ∪ recall.

        The whole keep → recall → screen → render pipeline, in the context
        plugin's process: one decision call over the conversation, the recall
        funnel on the store, the recall screen, the new live state, the trace
        event, and the publish of the new state to the conversation's context.
        """
        store = services.store
        policy = services.policy
        settings = policy.settings
        agent, subagent, model = services.agent, services.subagent, services.model
        prompt_window = services.prompt_window
        context_tokens = services.context_tokens
        logger_now = services.logger
        try:
            in_hand_ids = self.decode_state(state).turn_ids
        except ValueError as exc:
            raise _tool_error(str(exc)) from None
        stored = await off_loop(store.context)
        if stored is not None:
            try:
                self.decode_state(stored)
            except ValueError as exc:
                raise _tool_error(str(exc)) from None
        turn_ids = list(in_hand_ids)

        async def ask_model(
            agent: str,
            subagent: str,
            model: str,
            material_messages: list[dict[str, Any]],
            *,
            usage: str = "",
        ) -> str:
            return await services.ask(
                agent,
                subagent,
                model,
                DecisionMaterial(messages=material_messages, usage=usage),
                usage=usage,
            )

        async def screen_model(
            agent: str,
            subagent: str,
            model: str,
            material_messages: list[dict[str, Any]],
        ) -> str:
            return await services.screen(
                agent,
                subagent,
                model,
                DecisionMaterial(messages=material_messages),
            )

        async def write_trace(event: dict[str, Any]) -> None:
            if services.tracing:
                await services.trace(event)

        # **The recall's domain is the whole log outside the context.**  Every
        # turn not in hand is a candidate the recall condition filters; the
        # retrieval legs page that set, but the denominator the report counts
        # against is the set itself.  One COUNT, read here rather than per
        # answer, because the same figure is what the model's "recalled 0/N" is
        # read from.
        outside = max(await off_loop(store.count) - len(turn_ids), 0)
        tracing = services.tracing
        # **The conversation is the input.**  The rebuild runs at the first
        # boundary, after the turn's message was appended (or mid-turn, after a
        # cut-in); there is no separate prompt to pass.
        usage, _used = context_usage(context_tokens, prompt_window)
        if selection is not None:
            # **The caller's selection** — the model's own call, or the harness
            # carrying the selection the decision model returned.  A refusal is
            # a tool error: this caller handed in the arguments.
            decision, refusal = decisions.parse_with_reason(
                json.dumps(dict(selection), ensure_ascii=False)
            )
            if decision is None:
                raise _tool_error(f"the selection could not be read: {refusal}")
        else:
            # **A direct RPC caller that asked the decision model.**  The agent
            # loop never uses this path: its harness calls the helper first and
            # passes the selection, so the tool pair carries the arguments from
            # the start.  Here the raw answer is mapped to the internal
            # selection and read by the same parser as any other.
            answer = await _helper_answer(
                logger_now,
                "recall_decision",
                "decision",
                lambda: ask_model(agent, subagent, model, messages, usage=usage),
            )
            raw = answer["arguments"]
            if answer["failure"] or not raw:
                logger_now.info("recall_not_needed reason=no_decision")
                raise _tool_error(
                    f"the decision model did not answer: {answer['failure']}"
                )
            try:
                try:
                    arguments = json.loads(raw)
                except ValueError:
                    raise ValueError("the reply is not one JSON object") from None
                if not isinstance(arguments, dict):
                    raise ValueError("the reply is not one JSON object")
                used = decisions.rebuild_selection(
                    arguments.get("keep"),
                    arguments.get("recall"),
                )
            except ValueError as exc:
                logger_now.info("recall_decision_unreadable reason=%s", exc)
                raise _tool_error(f"the selection could not be read: {exc}") from None
            decision, refusal = decisions.parse_with_reason(
                json.dumps(used, ensure_ascii=False)
            )
            if decision is None:
                logger_now.info("recall_not_needed reason=no_decision")
                raise _tool_error(f"the selection could not be read: {refusal}")
        # **What was decided, before what it led to.**  Every line below reports
        # an outcome — `recall_not_needed`, `recall_abandoned`, `recall_rebuilt`
        # — and none of them carries the two fields that chose it.
        logger_now.info("recall_decided %s", _decision_words(decision))
        head = _head(messages)
        head_tokens = estimate_message_tokens(head) if tracing and head else 0
        carried_tokens = (
            estimate_turn_tokens(messages[-carried:]) if tracing and carried > 0 else 0
        )

        def trace_base() -> dict[str, Any]:
            """What every rebuild event carries, traced or not."""
            return {
                "v": TRACE_VERSION,
                "id": uuid.uuid4().hex,
                "at": now(),
                "slife2_version": __version__,
                "agent": agent,
                "subagent": subagent,
                "model": model,
                "database": str(store.path),
                "prompt_window": prompt_window,
                "context_tokens": context_tokens,
                "settings": {
                    "ceiling": settings.ceiling,
                    "recall_page_limit": settings.recall_page_limit,
                    "min_similarity": settings.min_similarity,
                    "keyword_weight": settings.keyword_weight,
                    "rerank_min_score": settings.rerank_min_score,
                    "compact_at": settings.compact_at,
                },
                "policy": policy.name,
                "policy_kind": policy.kind,
                "in_hand": [int(turn_id) for turn_id in turn_ids],
                "outside": outside,
                "carried": carried,
                "head_tokens": head_tokens,
                "carried_tokens": carried_tokens,
                "decision": {
                    "keep": None if decision.keep is None else list(decision.keep),
                    "recall": decision.recall,
                },
            }

        async def traced_costs(target_ids: Sequence[int]) -> list[dict[str, Any]]:
            """Per-turn estimated costs for an in-hand exit; empty when not tracing."""
            if not tracing:
                return []
            wanted = [int(turn_id) for turn_id in target_ids]
            try:
                costs = await off_loop(_cost_of, store, wanted, policy)
            except Exception as exc:  # noqa: BLE001 — instrumentation, not the work
                logger_now.debug(
                    "context_trace_costs_failed reason=%s",
                    failure_text(exc),
                )
                return []
            return [
                {"turn_id": turn_id, "cost": int(costs.get(turn_id, 0))}
                for turn_id in wanted
            ]

        def recall_trace(
            base_now: Sequence[int],
            stage_now: RecallStage | None,
            screened_now: list[int] | None,
            screen_status: str,
        ) -> dict[str, Any] | None:
            """The recall funnel's stages, in the one shape the replay reads."""
            if stage_now is None:
                return None
            return {
                "status": stage_now.status,
                "question": stage_now.question,
                "ask": stage_now.ask,
                "embedder": stage_now.embedder,
                "rerank_model": stage_now.rerank_model,
                "ranked": [[int(tid), sim] for tid, sim in stage_now.ranked],
                "gated": [int(tid) for tid in stage_now.gated],
                "reranked": [[int(tid), score] for tid, score in stage_now.scored],
                "order": [int(tid) for tid in stage_now.order],
                "costs": {
                    str(int(tid)): int(cost) for tid, cost in stage_now.costs.items()
                },
                "base_cost": int(stage_now.base_cost),
                "budget": int(stage_now.budget),
                "kept": [int(tid) for tid in stage_now.kept],
                "over_budget": [int(tid) for tid in stage_now.over_budget],
                "headroom": stage_now.headroom,
                "rerank": stage_now.rerank,
                "screen": (
                    {
                        "status": screen_status,
                        "offered": union_turns(base_now, stage_now.kept),
                        "kept": (
                            None
                            if screened_now is None
                            else [int(tid) for tid in screened_now]
                        ),
                    }
                    if stage_now.kept
                    else None
                ),
            }

        # A keep-list is an **intersection** with what is in hand.  A model that
        # names a turn it can no longer see has made a mistake it cannot be told
        # about — there is no turn to refuse — so the id is dropped and the log
        # says so, which is where whoever has to explain a missing turn looks.
        in_hand = {int(turn_id) for turn_id in turn_ids}
        recalled: list[int] = []
        rerank = ""
        headroom = ""
        over_budget: list[int] = []
        screened: list[int] | None = None
        screen = ""
        keep_in_hand = len(turn_ids)
        recalled_pool = 0
        stage: RecallStage | None = None
        if decision.asks_for_nothing:
            # The ordinary case: the turns in hand are the answer, and they
            # stand as the conversation already holds them.
            logger_now.info("recall_not_needed reason=context_sufficient")
            if tracing:
                kept_now = [int(turn_id) for turn_id in turn_ids]
                await write_trace(
                    {
                        **trace_base(),
                        "reason": "asked",
                        "base": kept_now,
                        "keep_in_hand": len(turn_ids),
                        "recall": None,
                        "pre_screen": kept_now,
                        "final": kept_now,
                        "rendered": {
                            "turns": await traced_costs(kept_now),
                            "tokens": estimate_turn_tokens(messages),
                        },
                        "changed": False,
                    }
                )
            return _in_hand(messages, turn_ids, outside, reason="asked")
        else:
            base = (
                list(turn_ids)
                if decision.keep is None
                else sorted(turn_id for turn_id in decision.keep if turn_id in in_hand)
            )
            keep_in_hand = len(base)
            unknown = (
                []
                if decision.keep is None
                else [turn_id for turn_id in decision.keep if turn_id not in in_hand]
            )
            if unknown:
                logger_now.info("recall_kept_ids_unknown ids=%s", unknown)
            if decision.keep is not None and decision.keep and not base:
                # **A keep-list that named nothing in hand did not say "clear".**
                logger_now.info("recall_kept_nothing_known ids=%s", decision.keep)
                raise _tool_error("the keep-list named no turn in hand")
            if decision.recall is not None:
                stage = await self._recall_into(
                    services,
                    decision.recall,
                    base,
                    turn_ids,
                    prompt_window,
                )
                recalled = stage.kept
                rerank = stage.rerank
                headroom = stage.headroom
                over_budget = stage.over_budget
                recalled_pool = len(recalled)
                if recalled:
                    screened, screen = await self._screen_into(
                        services,
                        recalled,
                        base,
                        messages,
                        carried,
                    )

        target = (
            screened if screened is not None else union_turns(base, recalled)
        )
        if target == sorted(in_hand):
            # The decision happens to equal what is in hand even though it was
            # asked for — same set, so the same context, and re-rendering it
            # would only cost a fetch and a write.
            logger_now.info("recall_not_needed reason=context_unchanged")
            if tracing:
                kept_now = [int(turn_id) for turn_id in turn_ids]
                await write_trace(
                    {
                        **trace_base(),
                        "reason": (
                            "recalled" if decision.recall is not None else "asked"
                        ),
                        "base": [int(turn_id) for turn_id in base],
                        "keep_in_hand": keep_in_hand,
                        "recall": recall_trace(base, stage, screened, screen),
                        "pre_screen": union_turns(base, recalled),
                        "final": kept_now,
                        "rendered": {
                            "turns": await traced_costs(kept_now),
                            "tokens": estimate_turn_tokens(messages),
                        },
                        "changed": False,
                    }
                )
            return _in_hand(
                messages,
                turn_ids,
                outside,
                rerank=rerank,
                screen=screen,
                headroom=headroom,
                over_budget=over_budget,
                reason="recalled" if decision.recall is not None else "asked",
                keep_in_hand=keep_in_hand,
                recalled_pool=recalled_pool,
            )

        rows, missing = await off_loop(_rows, store, target)
        # **A named turn with no row, or a row whose body cannot be read, is
        # damage the rebuild refuses.**  The list and the log disagree — a file
        # was rebuilt or pruned underneath — and a context assembled from part
        # of a selection is neither what the model decided nor what it had.  The
        # ids and the repair are the tool error; the turn keeps the context it
        # had, and the operator repairs the store.
        if missing or _damaged(rows):
            logger_now.error(
                "recall_abandoned missing=%s unreadable=%s",
                missing,
                _damaged(rows),
            )
            raise _tool_error(
                "the selected turns cannot be read: "
                + (f"turn(s) {missing} have no row; " if missing else "")
                + (
                    f"the stored body of turn(s) {_damaged(rows)} cannot be read; "
                    if _damaged(rows)
                    else ""
                )
                + "repair the turn store (restore a backup, or delete it and "
                "start afresh)"
            )
        if len(rows) != len(target):
            logger_now.error("recall_abandoned reason=unfetchable")
            raise _tool_error("the selected turns could not be fetched")

        rebuilt = policy.render(rows, head=head)
        # The carried tail goes back verbatim, after the turns.  It is the one
        # part of the list no turn in `turn_ids` describes, so it is the one part
        # a rebuild cannot reconstruct — and dropping it would silently delete
        # the user's own message from a turn that was cut off mid-flight.
        if carried > 0:
            rebuilt.extend(dict(message) for message in messages[-carried:])
        if tracing:
            per_turn_costs = {
                int(row["turn_id"]): int(policy.turn_cost(row["messages"]))
                for row in rows
            }
            await write_trace(
                {
                    **trace_base(),
                    "reason": "",
                    "base": [int(turn_id) for turn_id in base],
                    "keep_in_hand": keep_in_hand,
                    "recall": recall_trace(base, stage, screened, screen),
                    "pre_screen": union_turns(base, recalled),
                    "final": [int(turn_id) for turn_id in target],
                    "rendered": {
                        "turns": [
                            {
                                "turn_id": int(turn_id),
                                "cost": per_turn_costs[int(turn_id)],
                            }
                            for turn_id in target
                            if int(turn_id) in per_turn_costs
                        ],
                        "tokens": estimate_turn_tokens(rebuilt),
                    },
                    "changed": True,
                }
            )
        # **A private rebuild stops here.**  The decision belongs to the
        # caller's own turn and is returned without a write: a task records
        # nothing, so its selection must not move the conversation it stands in
        # for.
        if publish:
            # Published before the caller is told, and a failure here **fails
            # the rebuild**.  The list is authoritative (SDD §5.5): the caller
            # adopts this answer as its context, so returning the in-memory
            # rebuild while the *persisted* list did not move leaves the two
            # disagreeing.
            await off_loop(
                store.set_context,
                self.encode_state(DualLiveState(turn_ids=list(target))),
            )
        logger_now.info(
            "recall_rebuilt turns=%d recalled=%d published=%s",
            len(target),
            len(set(target) - in_hand),
            publish,
        )
        return {
            "messages": rebuilt,
            "turn_ids": target,
            # **Always a change here, and it is not a comparison any more.**
            "changed": True,
            # What survived the decision, what came back from the log, and what
            # the caller held before it.
            "kept": len(set(target) & in_hand),
            "in_hand": len(turn_ids),
            "outside": outside,
            "recalled": len(set(target) - in_hand),
            "keep_in_hand": keep_in_hand,
            "recalled_pool": recalled_pool,
            "rerank": rerank,
            "screen": screen,
            "headroom": headroom,
            "over_budget": over_budget,
            # There *was* a decision — this path is only reached past the
            # `None` branch — so no failure is owed to the caller.
            "decision": "",
            # A changed answer has no no-op to name; the key is present so the
            # shape is one shape (`_in_hand` carries the exit's name).
            "reason": "",
        }

    async def _recall_into(
        self,
        services: StoreServices,
        condition: dict[str, Any],
        base: list[int],
        in_hand: Sequence[int],
        prompt_window: int,
    ) -> RecallStage:
        """Run one recall condition, fit it, and report the rerank stage.

        **The arithmetic is the selected policy's**: the budget from `ceiling`
        and the kept turns' cost, the fit against the candidate costs, and the
        cost each turn is estimated at.  The stages are returned as a
        `RecallStage` rather than a tuple so the trace can record the funnel an
        offline replay later re-runs.

        **The recall is a funnel, and the floors and the budget decide
        membership.**  The store fuses the legs' pages into a pool that is their
        union; `min_similarity` drops measured noise; the cross-encoder reorders
        the survivors and drops those below `rerank_min_score`; the kept turns'
        estimated cost is subtracted from `ceiling × prompt_window`, and the
        budget spends what is left.  **No count cuts the selection.**

        **One budget, and it is the ceiling's.**  The kept turns are estimated
        first — and are never cut — and the recall may spend what they leave.

        **Every turn in hand is excluded from what is recalled.**  The decision
        model read the whole conversation, so a turn it left out of the
        keep-list was left out deliberately.

        **The decision's sentences are the questions.**  A keyword-only recall
        keeps its query as the one meaning question, and a period recall has no
        question at all.
        """
        store = services.store
        policy = cast(DualGranularityPolicy, services.policy)
        logger_now = services.logger
        settings = policy.settings
        query = str(condition.get("query") or "")
        raw_sentences = condition.get("sentences")
        sentences = [
            str(sentence).strip()
            for sentence in (raw_sentences if isinstance(raw_sentences, list) else [])
            if str(sentence).strip()
        ]
        since = condition.get("since") or None
        until = condition.get("until") or None
        anchor = condition.get("anchor") or None
        if (query or sentences) and anchor:
            # Relevance decides which end a question is spent from, so an anchor
            # beside one is not consulted.  Logged rather than dropped silently.
            logger_now.info("recall_anchor_ignored anchor=%s", anchor)
            anchor = None

        # The meaning leg's questions are the decision's sentences; a period
        # recall has no question, and a keyword-only recall has only its query.
        question = bool(query or sentences)
        stage = RecallStage(question=question)
        asker = await services.embedder() if question else None
        if asker is not None:
            stage = replace(
                stage,
                embedder=str(getattr(asker, "identity", "") or ""),
                rerank_model=str(getattr(asker, "rerank_model", "") or ""),
            )

        # What the kept turns already cost, which is what the recall's budget is
        # the headroom *below*.
        base_cost = sum((await off_loop(_cost_of, store, base, policy)).values())
        stage = replace(stage, base_cost=base_cost)
        budget = policy.recall_budget(
            prompt_window=prompt_window, base_cost=base_cost, ceiling=settings.ceiling
        )
        stage = replace(stage, budget=budget)
        if budget <= 0:
            logger_now.info("recall_no_headroom base=%d", base_cost)
            return replace(stage, headroom="none", status="no_headroom")

        # The pool is the ranker's, and it is a configured retrieval width: no
        # count cuts the selection afterwards.
        try:
            ranked = await store.recall(
                query=query,
                sentences=sentences,
                embedder=asker,
                since=since,
                until=until,
                anchor=anchor,
                limit=settings.recall_page_limit,
                # **What is in hand, not only what was kept.**
                exclude=in_hand,
                keyword_weight=settings.keyword_weight,
            )
        except EmptyQuery:
            # **A query with no term is not a keyword leg**, and the store is
            # the one place that rule is written.
            logger_now.info("recall_query_has_no_term")
            return replace(stage, status="empty_query")
        stage = replace(stage, ranked=list(ranked))
        gated = gate_ranked(ranked, settings.min_similarity)
        order = [turn_id for turn_id, _ in gated]
        stage = replace(stage, gated=list(order))
        if not order:
            return replace(stage, status="no_candidates")
        ask = " ".join(sentences).strip() or query.strip()
        rerank = ""
        if ask:
            order, rerank, scored = await self._rerank_into(services, order, ask, settings)
            stage = replace(stage, ask=ask, rerank=rerank, scored=scored)
            if not order:
                return replace(stage, status="no_candidates")
        # **No count cut.**  What passed the floors is what the budget may buy.
        costs = await off_loop(_cost_of, store, order, policy)
        stage = replace(stage, order=list(order), costs=costs)
        kept = policy.fit(order, costs, budget, question=question)
        kept_set = set(kept)
        over_budget = [turn_id for turn_id in order if turn_id not in kept_set]
        if over_budget:
            logger_now.info("recall_over_budget ids=%s", over_budget)
        return replace(stage, kept=list(kept), over_budget=over_budget)

    async def _rerank_into(
        self,
        services: StoreServices,
        order: list[int],
        ask: str,
        settings: Any,
    ) -> tuple[list[int], str, list[tuple[int, float]]]:
        """Reorder the pool with the provider's cross-encoder."""
        logger_now = services.logger
        if not ask or not order:
            return order, "", []
        rows = await off_loop(_strict_records, services.store, order)
        if not rows:
            return order, "failed", []
        ids = [int(record.turn_id) for record in rows]
        documents = [_rerank_text(record.messages) for record in rows]
        try:
            scored = await services.rerank(ask, documents, len(documents))
        except Exception as exc:  # noqa: BLE001 — an optional stage's failure
            logger_now.info("recall_rerank_failed reason=%s", failure_text(exc))
            logger_now.debug("the rerank call raised", exc_info=True)
            return order, "failed", []
        if scored is None:
            # No `rerank_model` on this endpoint: a capability answer, not a
            # failure, and nothing to log per turn.
            return order, "unavailable", []
        if not scored:
            logger_now.info("recall_rerank_empty")
            return order, "empty", []
        every = [(ids[index], float(score)) for index, score in scored]
        kept: list[int] = []
        for index, score in scored:
            if score >= settings.rerank_min_score:
                turn_id = ids[index]
                if turn_id not in kept:
                    kept.append(turn_id)
        logger_now.info("recall_reranked candidates=%d kept=%d", len(ids), len(kept))
        if not kept:
            logger_now.info("recall_reranked_nothing")
            return [], "", every
        return kept, "", every

    async def _screen_into(
        self,
        services: StoreServices,
        recalled: list[int],
        base: list[int],
        messages: list[dict[str, Any]],
        carried: int,
    ) -> tuple[list[int], str]:
        """Make the second keep over the complete context, and report why not."""
        logger_now = services.logger
        shown = union_turns(base, recalled)
        records = await off_loop(_strict_records, services.store, shown)
        context = messages_from_turns(
            [record.to_wire() for record in records], head=_head(messages)
        )
        if carried > 0:
            context.extend(dict(message) for message in messages[-carried:])
        try:
            text = await services.screen(
                services.agent,
                services.subagent,
                services.model,
                DecisionMaterial(messages=context),
            )
        except Unanswered as exc:
            logger_now.info(
                "recall_screen_unanswered reason=%s fallback=recall", exc.reason
            )
            return shown, "failed"
        except Exception as exc:  # noqa: BLE001 — an optional stage's failure
            logger_now.info(
                "recall_screen_failed reason=%s fallback=recall",
                failure_text(exc),
            )
            logger_now.debug("the recall screen call raised", exc_info=True)
            return shown, "failed"
        chosen, reason = decisions.parse_screen(text)
        if chosen is None:
            logger_now.info("recall_screen_unreadable reason=%s fallback=recall", reason)
            return shown, "unreadable"
        offered = set(shown)
        unknown = [turn_id for turn_id in chosen if turn_id not in offered]
        if unknown:
            logger_now.info("recall_screen_unknown ids=%s", unknown)
        wanted = set(chosen)
        final = [turn_id for turn_id in shown if turn_id in wanted]
        if chosen and not final:
            logger_now.info(
                "recall_screen_unreadable reason=the keep-list named no "
                "turn in the context fallback=recall"
            )
            return shown, "unreadable"
        logger_now.info(
            "recall_screened candidates=%d kept=%d",
            len(recalled),
            len(set(final) & set(recalled)),
        )
        return final, ""


# ── the plugin's helper answer, for this kind's helper and direct paths ─────


async def _helper_answer(
    logger: logging.Logger,
    subject: str,
    who: str,
    called: Any,
) -> dict[str, Any]:
    """One helper's forced call: its raw arguments, or its LLM call's failure.

    **One call, no parse, no repair.**  What the model returned is handed to
    the harness tool as it came; the tool checks it and answers with a tool
    error when it cannot be used.  The `failure` field is the one failure a
    helper reports — the model call failed or did not answer with the forced
    tool — and the harness writes the tool pair's result from it without
    executing the tool.
    """
    try:
        arguments = await called()
        logger.debug("%s_reply %r", subject, arguments)
        return {"arguments": arguments, "failure": ""}
    except Unanswered as exc:
        logger.info("%s_unanswered reason=%s", subject, exc.reason)
        return {"arguments": "", "failure": exc.reason}
    except Exception as exc:  # noqa: BLE001 — a fallback, not a failure mode
        logger.info("%s_failed reason=%s", subject, failure_text(exc))
        logger.debug("the %s call raised", who, exc_info=True)
        return {"arguments": "", "failure": failure_text(exc)}


def _tool_error(sentence: str) -> ToolError:
    """A model-facing tool refusal, in the exception type the plugin raises."""
    return ToolError(sentence)


# ── small shared readers, moved verbatim from the plugin and runtime ─────────


@dataclass
class RecallStage:
    """What one recall condition did, from the raw ranking to the fitted selection.

    **The rebuild's report reads four fields; the trace reads the funnel.**  The
    report takes `kept`, `rerank`, `headroom` and `over_budget` — the shape the
    model-facing answer always had.  A trace event also records the stages that
    led there (`ranked`, `gated`, `scored`, `order`, `costs`, `base_cost`,
    `budget`), so an offline replay can put another policy through the same
    recorded pool without a model or an embedder call.
    """

    kept: list[int] = field(default_factory=list)
    rerank: str = ""
    headroom: str = ""
    over_budget: list[int] = field(default_factory=list)
    #: `asked`, `no_headroom`, `empty_query` or `no_candidates`.
    status: str = "asked"
    #: Whether a question was asked — which fit the policy uses.
    question: bool = False
    #: The one question the cross-encoder was asked, or `""`.
    ask: str = ""
    #: The store's fused ranking, as `(turn_id, measured similarity or None)`.
    ranked: list[tuple[int, float | None]] = field(default_factory=list)
    #: The candidates that passed `min_similarity`.
    gated: list[int] = field(default_factory=list)
    #: Every candidate the reranker scored, as `(turn_id, score)` in its order.
    scored: list[tuple[int, float]] = field(default_factory=list)
    #: The candidates that passed the reranker's floor, in its order.
    order: list[int] = field(default_factory=list)
    #: Estimated cost of every candidate in `order`.
    costs: dict[int, int] = field(default_factory=dict)
    base_cost: int = 0
    budget: int = 0
    #: The embedding model's identity, when the recall opened one.
    embedder: str = ""
    #: The cross-encoder model the endpoint serves, or `""`.
    rerank_model: str = ""


def _head(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The caller's system message, if it leads with one.

    Kept rather than re-rendered: the prompt is a property of the conversation
    and was rendered when it started, and a rebuild that re-rendered it would be
    this plugin deciding something it was not asked about
    (`slife2.libs.turn.prompt`).
    """
    if messages and messages[0].get("role") == "system":
        return messages[0]
    return None


def _rows(
    store: TurnStore, turn_ids: list[int]
) -> tuple[list[dict[str, Any]], list[int]]:
    """The stored rows, **with damage carried rather than dropped**."""
    records, missing = store.fetch_turns(turn_ids)
    return [record.to_wire() for record in records], missing


def _damaged(rows: list[dict[str, Any]]) -> list[int]:
    return [int(row["turn_id"]) for row in rows if bool(row.get("unreadable"))]


def _strict_records(store: TurnStore, turn_ids: list[int]) -> list[Any]:
    """Those rows, with a missing or damaged one as the tool's error."""
    try:
        return store.turns_by_ids(turn_ids)
    except (MissingTurns, UnreadableTurns) as exc:
        raise ToolError(str(exc)) from None


def _cost_of(
    store: TurnStore, turn_ids: list[int], policy: Any
) -> dict[int, int]:
    """What each of those turns costs, by the selected policy's estimate."""
    return {
        record.turn_id: policy.turn_cost(record.messages)
        for record in _strict_records(store, turn_ids)
    }


def _decision_words(decision: Any) -> str:
    """The decision's two fields as `recall_decided` spells them."""
    if decision.keep is None:
        keep = decisions.KEEP_ALL
    elif not decision.keep:
        keep = decisions.KEEP_NONE
    else:
        keep = ",".join(str(turn_id) for turn_id in decision.keep)
    recall = (
        "none"
        if decision.recall is None
        else json.dumps(decision.recall, ensure_ascii=False)
    )
    return f"keep={keep} recall={recall}"


def _in_hand(
    messages: Sequence[dict[str, Any]],
    turn_ids: Sequence[int],
    outside: int,
    rerank: str = "",
    screen: str = "",
    headroom: str = "",
    over_budget: Sequence[int] = (),
    reason: str = "",
    keep_in_hand: int | None = None,
    recalled_pool: int = 0,
) -> dict[str, Any]:
    """The answer when the turns in hand are what the turn runs on.

    **Two of `rebuild`'s exits are this one outcome** — a decision that asks
    for nothing, and one whose recall ran and found nothing — and they are one
    dict because nothing was fetched, nothing was written, and the caller's
    list stands.
    """
    return {
        "messages": list(messages),
        "turn_ids": list(turn_ids),
        "changed": False,
        "kept": len(turn_ids),
        "in_hand": len(turn_ids),
        "outside": outside,
        "recalled": 0,
        "keep_in_hand": (len(turn_ids) if keep_in_hand is None else keep_in_hand),
        "recalled_pool": recalled_pool,
        "rerank": rerank,
        "screen": screen,
        "headroom": headroom,
        "over_budget": list(over_budget),
        "decision": "",
        "reason": reason,
    }


def _empty_restore(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """The restore answer for a conversation whose context has no stored turns."""
    return {
        "messages": list(messages),
        "turn_ids": [],
        "turns": [],
        "missing": [],
        "unreadable": [],
    }


def _compact_value(arguments: Any) -> Any:
    """The `compact` value in a raw selector answer, **without checking it**.

    A transport conversion, not a legality check: a JSON-object text has its
    `compact` field taken out, and anything else is handed on as it came.
    `parse_live` is the one check, and it runs on the result of this for both
    the selector's answer and the model's own call.
    """
    raw = arguments
    if isinstance(raw, str) and raw:
        try:
            raw = json.loads(raw)
        except ValueError:
            return raw
    if isinstance(raw, dict):
        return raw.get("compact", raw)
    return raw


def _assembled(
    reply: HelperReply, field: str, keys: tuple[str, ...], outcome: str
) -> HelperArguments:
    """One helper reply as the harness tool's arguments, or its failure result.

    **The one mapping from a helper's answer to a tool call**, for both
    decision tools: a failed assembly becomes the pair result (the tool is not
    executed), and a successful one is projected onto the tool's own argument
    names as it came — legality is the tool's check, not this function's.
    """
    if reply.failure:
        return HelperArguments(
            failure=decisions.assembly_failure(reply.failure, outcome)
        )
    selection = selection_from_arguments(reply.arguments, field)
    return HelperArguments(arguments={key: selection.get(key) for key in keys})


def _rebuild_answer(
    messages: list[Message], rebuilt: Rebuilt, prompt_window: int
) -> str:
    """The model-facing report after a rebuild, sized from the list it left."""
    tokens = context_usage(
        estimate_turn_tokens([message.to_record() for message in messages]),
        prompt_window,
    )[0]
    return decisions.rebuild_report(
        keep_in_hand=rebuilt.keep_in_hand,
        in_hand=rebuilt.in_hand,
        recalled_pool=rebuilt.recalled_pool,
        outside=rebuilt.outside,
        final_keep=rebuilt.kept + rebuilt.recalled,
        rerank=rebuilt.rerank,
        screen=rebuilt.screen,
        headroom=rebuilt.headroom,
        over_budget=rebuilt.over_budget,
        tokens=tokens,
    )


def _funnel_ids(recall: Mapping[str, Any]) -> list[int]:
    """Every turn id the recorded recall funnel named, in first-seen order."""
    found: list[int] = []
    for pair in recall.get("ranked") or []:
        found.append(int(pair[0]))
    for turn_id in recall.get("gated") or []:
        found.append(int(turn_id))
    for pair in recall.get("reranked") or []:
        found.append(int(pair[0]))
    for turn_id in recall.get("order") or []:
        found.append(int(turn_id))
    for turn_id in recall.get("kept") or []:
        found.append(int(turn_id))
    return list(dict.fromkeys(found))


def _replayed_order(recall: Mapping[str, Any], policy: Any) -> list[int]:
    """The candidate order *policy*'s floors leave from the recorded funnel."""
    ranked = [
        (int(pair[0]), None if pair[1] is None else float(pair[1]))
        for pair in recall.get("ranked") or []
    ]
    gated = [
        turn_id
        for turn_id, _ in gate_ranked(ranked, policy.settings.min_similarity)
    ]
    reranked = [
        (int(pair[0]), float(pair[1])) for pair in recall.get("reranked") or []
    ]
    if not reranked:
        return gated
    order: list[int] = []
    seen: set[int] = set()
    for turn_id, score in reranked:
        if score >= policy.settings.rerank_min_score and turn_id not in seen:
            seen.add(turn_id)
            order.append(turn_id)
    return order
