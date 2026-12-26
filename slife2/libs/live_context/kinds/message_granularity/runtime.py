"""The `message_granularity` kind's flow: live state, agent side, store-side pipeline.

**One kind, two halves, the same package.**  The agent-side half answers the
turn servers: the message keep-list state (`MGState`), the message view, and
the parameterless harness tools (`_context_select`, `_context_trim`,
`context_usage`) whose bodies ask the decision model inside the context plugin
and apply the result to the live state.  The store-side half answers the
context plugin's RPC endpoints: `restore` renders the kept messages from their
rows; `rebuild` runs the keep → recall → screen → closure → budget pipeline
over in-memory message documents and returns the new keep-list; `trim` runs the
transient keep over the visible rows and returns the ids to hide.

**The agent never sees a message id.**  The decision model reads an in-memory
document (a header plus one JSON row per message; `document.py`), paged under
the decision input budget; the harness enforces legality (`selection.py`) and
the message budget, trimming whole atoms earliest-first and never refusing on
the automatic path.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from fastmcp.exceptions import ToolError

from slife2 import __version__
from slife2.helpers.clock import now
from slife2.helpers.threads import off_loop
from slife2.lab.trace import TRACE_VERSION
from slife2.libs.live_context.contract import (
    AgentContext,
    ContextTransport,
    DecisionCall,
    DecisionMaterial,
    DecisionTool,
    Restored,
    StoreServices,
    Unanswered,
    context_messages,
    gate_ranked,
    opening_index,
    read_messages,
    tool_for,
)
from slife2.libs.live_context.kinds.message_granularity import (
    selection,
)
from slife2.libs.live_context.kinds.message_granularity import tools as mg_tools
from slife2.libs.live_context.kinds.message_granularity.document import (
    CURRENT_PREFIX,
    Row,
    fixed_rows,
    header_text,
    pack_pages,
    rows_for_turn,
    rows_from_wire,
    view_messages,
)
from slife2.libs.live_context.kinds.message_granularity.policy import (
    MessageGranularityPolicy,
)
from slife2.libs.plugin.protocol import describe, unreadable
from slife2.libs.store.db import (
    MissingTurns,
    TurnStore,
    UnreadableTurns,
    assistant_message,
    user_message,
)
from slife2.libs.store.textindex import EmptyQuery
from slife2.libs.turn.context import (
    context_usage,
    failure_text,
    normalise_mids,
    turn_note,
    with_note,
)
from slife2.libs.turn.events import ContextRebuilt, ViewCompacted
from slife2.libs.turn.loop import AutoCall
from slife2.libs.turn.messages import Message
from slife2.libs.turn.prompt import render_instruction
from slife2.libs.turn.tokens import (
    estimate_message_tokens,
    estimate_text_tokens,
    estimate_turn_tokens,
)

logger = logging.getLogger(__name__)

#: The directory holding this kind's forced-call instructions.
TEMPLATES = Path(__file__).parent / "templates"

#: How much of a candidate a cross-encoder reads: its exchange, bounded.
RERANK_DOC_CHARS = 2000

#: The one task paragraph each decision carries (the field rules are the schema's).
DECISION_TEMPLATES = {
    "select": "select.j2",
    "screen": "screen.j2",
    "trim": "trim.j2",
}


@dataclass
class MGState:
    """The message-granularity live state for one conversation (or task clone).

    `kept` is the persisted part: the ordered message addresses
    (`{turn_id}.{index}`) of the saved turns the live context is made of; the
    system prompt and the running turn's tail are never in it.  `hidden`,
    `compact_hold`, `rebuilt` and `turn_opening` are the turn-scoped working
    fields.
    """

    #: Saved-turn message addresses kept, in time order.  Persisted as
    #: `{"kept": [...]}` under `context.state`.
    kept: list[str] = field(default_factory=list)
    #: Whole saved turns kept by a state written for `dual_granularity` (a
    #: switched conversation): expanded to message addresses on restore and
    #: appended whole on save.  `None` when the state is message addresses.
    whole_turns: list[int] | None = None
    #: The visible ids this turn's trim has hidden; turn-scoped, never persisted.
    hidden: set[str] = field(default_factory=set)
    compact_hold: bool = False
    rebuilt: bool = False
    turn_opening: int = 0


@dataclass
class MGRecallStage:
    """One recall condition's funnel, for the report and the trace."""

    kept: list[int] = field(default_factory=list)
    rerank: str = ""
    status: str = "asked"
    question: bool = False
    ask: str = ""
    embedder: str = ""
    rerank_model: str = ""
    ranked: list[tuple[int, float | None]] = field(default_factory=list)
    gated: list[int] = field(default_factory=list)
    scored: list[tuple[int, float]] = field(default_factory=list)
    order: list[int] = field(default_factory=list)


class MessageGranularityRuntime:
    """The `message_granularity` flow — the kind's agent-side and store-side halves."""

    def __init__(self, policy: MessageGranularityPolicy) -> None:
        self.policy = policy

    # ── live state: codec and view ──────────────────────────────────────

    def fresh_state(self) -> MGState:
        """A brand-new conversation's live state: no saved messages kept."""
        return MGState()

    def initial_state(
        self, turn_ids: Sequence[int], messages: Mapping[int, Sequence[Any]]
    ) -> MGState:
        """The live state keeping every message of those saved turns."""
        kept: list[str] = []
        for turn_id in turn_ids:
            count = len(messages.get(int(turn_id)) or ())
            kept.extend(f"{int(turn_id)}.{index}" for index in range(count))
        return MGState(kept=kept)

    def encode_state(self, state: MGState) -> dict[str, Any]:
        """The persisted payload: the kind stamp around this kind's state.

        A message state is `{"kept": [...]}`.  A state that arrived as whole
        turns from `dual_granularity` and has not been rebuilt yet stays whole
        turns (`{"turn_ids": [...]}`), so either kind can read it again.
        """
        if state.whole_turns is not None and not state.kept:
            return {
                "kind": self.policy.kind,
                "state": {"turn_ids": [int(turn_id) for turn_id in state.whole_turns]},
            }
        return {
            "kind": self.policy.kind,
            "state": {"kept": [str(mid) for mid in state.kept]},
        }

    def decode_state(self, payload: Any) -> MGState:
        """The live state a stored payload describes.

        Accepts this kind's `{"kept": [...]}` state and the `dual_granularity`
        state (`{"turn_ids": [...]}` or its legacy bare turn-id list) as whole
        turns, so switching `live_context.policy` on an existing conversation
        carries its turns across.  Bare state objects (a direct RPC caller's
        state) are read the same way; anything else is damage.
        """
        if payload is None:
            return MGState()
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
            if kind not in ("message_granularity", "dual_granularity"):
                raise ValueError(
                    f"this conversation's live state names an unknown policy "
                    f"kind {kind!r}; known kinds: dual_granularity, "
                    f"message_granularity"
                )
            payload = payload.get("state")
        if isinstance(payload, list):
            turns = _turn_ids(payload)
            if turns is None:
                raise ValueError(
                    f"a stored value did not read as turn ids: live state "
                    f"turn_ids ({payload!r})"
                )
            return MGState(whole_turns=turns)
        if isinstance(payload, Mapping) and set(payload) == {"turn_ids"}:
            turns = _turn_ids(payload.get("turn_ids"))
            if turns is None:
                raise ValueError(
                    f"a stored value did not read as turn ids: live state "
                    f"turn_ids ({payload.get('turn_ids')!r})"
                )
            return MGState(whole_turns=turns)
        if not isinstance(payload, Mapping) or set(payload) != {"kept"}:
            raise ValueError(
                f"a stored live state is one object holding kept, not {payload!r}"
            )
        raw = payload.get("kept")
        if not isinstance(raw, list) or any(
            not isinstance(mid, str) or not _saved_address(mid) for mid in raw
        ):
            raise ValueError(
                f"a stored value did not read as message ids: live state kept "
                f"({raw!r})"
            )
        return MGState(kept=normalise_mids(raw))

    def new_turn(self, state: MGState) -> None:
        """A new turn's view starts whole; its rebuild attempt has not been made."""
        state.hidden.clear()
        state.compact_hold = False
        state.rebuilt = False

    def on_turn_saved(
        self, state: MGState, turn_id: int, messages: Sequence[Any]
    ) -> None:
        """A saved turn joins the live context: its messages `T.0..T.k` are kept."""
        if state.whole_turns is not None and not state.kept:
            state.whole_turns.append(int(turn_id))
            return
        state.kept.extend(
            f"{int(turn_id)}.{index}" for index in range(len(messages))
        )

    def opening(self, state: MGState) -> int:
        """Where the running turn's opening sits in the host's list."""
        return state.turn_opening

    def set_opening(self, state: MGState, index: int) -> None:
        """Move the running turn's opening index."""
        state.turn_opening = int(index)

    def state_turns(self, state: MGState) -> list[int]:
        """The saved turns the kept messages belong to, in order."""
        if state.whole_turns is not None and not state.kept:
            return list(state.whole_turns)
        turns: list[int] = []
        for mid in state.kept:
            turn = _turn_of(mid)
            if turn is not None and turn not in turns:
                turns.append(turn)
        return turns

    def present(self, messages: Sequence[Message], state: MGState) -> list[Message]:
        """The messages the model is sent: the live list minus the hidden ids.

        No annotation is written: the agent never sees a message id.
        """
        return view_messages(messages, state.hidden)

    def live_id(self, messages: Sequence[Message], index: int) -> str:
        """The internal id the loop's events name the message at *index* with."""
        return self.policy.live_id(messages, index)

    # ── agent side: restore ─────────────────────────────────────────────

    async def restore(
        self,
        transport: ContextTransport,
        identity: tuple[str, str],
        messages: Sequence[Message],
    ) -> Restored:
        """Put a conversation back on the messages it kept when it last stopped."""
        payload = await transport.context_tool(
            "restore",
            {
                "agent": identity[0],
                "subagent": identity[1],
                "messages": [message.to_wire() for message in messages],
            },
        )
        restored = read_messages(payload)
        state_payload = payload.get("state")
        if state_payload is None:
            raise unreadable("the context store", "return the live state", payload)
        try:
            state = self.decode_state(state_payload)
        except ValueError as exc:
            raise unreadable("the context store", "return the live state", payload) from exc
        turns = payload.get("turns")
        if not isinstance(turns, list):
            raise unreadable("the context store", "return the stored turns", payload)
        missing = payload.get("missing") or []
        unreadable_rows = payload.get("unreadable") or []
        if not isinstance(missing, list) or not isinstance(unreadable_rows, list):
            raise unreadable("the context store", "report the restore's damage", payload)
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
        context_tokens = 0
        if turns:
            last = turns[-1]
            if isinstance(last, dict):
                found = last.get("context_tokens")
                if isinstance(found, int) and not isinstance(found, bool):
                    context_tokens = found
        return Restored(messages=restored, state=state, context_tokens=context_tokens)

    # ── agent side: the turn boundary ───────────────────────────────────

    async def boundary_call(self, ctx: AgentContext) -> AutoCall | None:
        """The once-per-turn `_context_select` call, or `None`.

        **Parameterless.**  Unlike the dual kind, no helper assembles arguments
        before the call: the decision is asked inside the tool body over the
        in-memory document, so the harness call carries `{}`.
        """
        if ctx.state.rebuilt or ctx.live is None:
            return None
        ctx.state.rebuilt = True
        select = tool_for(ctx.policy, "select")
        if not ctx.live.declares(select.name):
            return None
        return AutoCall(select.name, arguments={})

    async def trim_call(self, ctx: AgentContext) -> AutoCall | None:
        """The automatic `_context_trim` call when `compact_at` is crossed."""
        if ctx.live is None:
            return None
        trim = tool_for(ctx.policy, "trim")
        if not ctx.live.declares(trim.name):
            return None
        settings = ctx.policy.settings
        if settings.compact_at <= 0 or ctx.state.compact_hold:
            return None
        if ctx.live.last_usage.total_tokens < ctx.prompt_window * settings.compact_at:
            return None
        visible = view_messages(ctx.messages, ctx.state.hidden)
        if not selection.selectable_ids(visible):
            return None
        return AutoCall(trim.name, arguments={})

    # ── agent side: the harness tool bodies ─────────────────────────────

    async def apply_tool(
        self, ctx: AgentContext, name: str, arguments: Mapping[str, Any]
    ) -> str:
        """Apply one of this kind's parameterless harness tools and answer its report."""
        by_name = {tool.name: tool for tool in ctx.policy.tools()}
        tool = by_name.get(name)
        if tool is None:
            raise KeyError(f"the {ctx.policy.kind!r} policy owns no tool {name!r}")
        if tool.role == "select":
            return await self._apply_select(ctx)
        if tool.role == "trim":
            return await self._apply_trim(ctx)
        if tool.role == "usage":
            return self._apply_usage(ctx)
        raise KeyError(f"the {ctx.policy.kind!r} policy's {tool.role!r} tool has no body")

    async def _apply_select(self, ctx: AgentContext) -> str:
        """`_context_select`: ask the store-side decision and adopt its keep-list."""
        opening = opening_index(ctx.messages)
        if opening is None:
            return "This turn has no opening message; nothing to rebuild."
        carried = len(ctx.messages) - opening
        had_hidden = bool(ctx.state.hidden)
        payload = await ctx.transport.context_tool(
            "rebuild",
            {
                "agent": ctx.identity[0],
                "subagent": ctx.identity[1],
                "messages": context_messages(ctx.messages),
                "state": self.encode_state(ctx.state),
                "model": ctx.model,
                "carried": carried,
                "publish": ctx.publish,
                "context_tokens": ctx.context_tokens,
                "prompt_window": ctx.prompt_window,
                "selection": None,
            },
        )
        rebuilt = read_messages(payload)
        state_payload = payload.get("state")
        if state_payload is None:
            raise unreadable("the context store", "return the live state", payload)
        try:
            state = self.decode_state(state_payload)
        except ValueError as exc:
            raise unreadable("the context store", "return the live state", payload) from exc
        changed = payload.get("changed")
        if not isinstance(changed, bool):
            raise unreadable(
                "the context store", "report whether the context changed", payload
            )
        counts = {
            key: _read_count(payload, key)
            for key in (
                "kept",
                "in_hand",
                "recalled_pool",
                "outside",
                "final_keep",
                "trimmed",
            )
        }
        texts = {
            key: payload.get(key, "")
            for key in ("rerank", "screen", "decision", "reason", "tokens")
        }
        for key, value in texts.items():
            if not isinstance(value, str):
                raise unreadable(
                    "the context store", f"report the rebuild's {key}", payload
                )
        ctx.messages[:] = rebuilt
        ctx.state.kept = list(state.kept)
        ctx.state.hidden.clear()
        ctx.state.compact_hold = False
        ctx.state.turn_opening = len(rebuilt) - carried
        if (changed or had_hidden) and ctx.live is not None:
            ctx.live.view_changed(ContextRebuilt(tuple(self.state_turns(ctx.state))))
        ctx.logger.info(
            "context_rebuilt %s changed=%s kept=%d in_hand=%d recalled=%d "
            "final=%d trimmed=%d decision=%s",
            ctx.subject or describe(ctx.identity),
            changed,
            counts["kept"],
            counts["in_hand"],
            counts["recalled_pool"],
            counts["final_keep"],
            counts["trimmed"],
            texts["decision"] or "ok",
        )
        return selection.rebuild_report(
            selection.RebuildReport(
                kept=counts["kept"],
                in_hand=counts["in_hand"],
                recalled_pool=counts["recalled_pool"],
                outside=counts["outside"],
                final_keep=counts["final_keep"],
                tokens=texts["tokens"],
                rerank=texts["rerank"],
                screen=texts["screen"],
                decision=texts["decision"],
                reason=texts["reason"],
                trimmed=counts["trimmed"],
            )
        )

    async def _apply_trim(self, ctx: AgentContext) -> str:
        """`_context_trim`: ask the store-side selector over the visible rows."""
        opening = opening_index(ctx.messages)
        if opening is None:
            return "This turn has no opening message; nothing to compact."
        carried = len(ctx.messages) - opening
        payload = await ctx.transport.context_tool(
            "trim",
            {
                "agent": ctx.identity[0],
                "subagent": ctx.identity[1],
                "messages": context_messages(ctx.messages),
                "state": self.encode_state(ctx.state),
                "hidden": sorted(ctx.state.hidden),
                "carried": carried,
                "model": ctx.model,
                "context_tokens": ctx.context_tokens,
                "prompt_window": ctx.prompt_window,
            },
        )
        dropped = payload.get("dropped")
        if not isinstance(dropped, list) or any(
            not isinstance(mid, str) for mid in dropped
        ):
            raise unreadable("the context store", "return the hidden ids", payload)
        seen = _read_count(payload, "seen")
        decision = payload.get("decision", "")
        tokens = payload.get("tokens", "")
        if not isinstance(decision, str) or not isinstance(tokens, str):
            raise unreadable("the context store", "report the trim", payload)
        ctx.state.hidden.update(dropped)
        ctx.state.compact_hold = len(dropped) == 0 or bool(decision)
        result = selection.Trimmed(
            seen=seen,
            dropped=len(dropped),
            decision=decision,
            tokens=tokens,
            hidden=sorted(ctx.state.hidden),
        )
        if dropped and ctx.live is not None:
            ctx.live.view_changed(ViewCompacted(tuple(sorted(ctx.state.hidden))))
        ctx.logger.info(
            "context_compact %s seen=%d dropped=%d decision=%s hold=%s",
            ctx.subject or describe(ctx.identity),
            result.seen,
            result.dropped,
            result.decision or "ok",
            ctx.state.compact_hold,
        )
        return selection.trim_report(result, recorded=ctx.recorded)

    def _apply_usage(self, ctx: AgentContext) -> str:
        """`context_usage`: the last measured call and the trim threshold."""
        last = ctx.live.last_usage.total_tokens if ctx.live is not None else 0
        return selection.usage_report(
            last,
            ctx.prompt_window,
            compact_at=ctx.policy.settings.compact_at,
        )

    # ── decision call shaping ───────────────────────────────────────────

    def decision_call(self, role: str, material: DecisionMaterial) -> DecisionCall:
        """The forced decision call for *role*, as this kind asks it.

        **System = the contract, user = the page's document.**  The material's
        `messages` is the document's one user message (built by the store-half
        runtime); the instruction is the kind's template for that role, and the
        forced tool is the kind's internal keep-list tool.  The material-is-not-
        instructions guard, the task and the legality rules are the template's
        and the schema's — the model never sees the agent's tool list or any id
        of the conversation being real.
        """
        template = DECISION_TEMPLATES.get(role)
        if template is None:
            raise KeyError(f"the message_granularity policy has no {role!r} decision call")
        instruction = render_instruction(TEMPLATES / template, usage=material.usage)
        if role == "select":
            tool = DecisionTool(
                mg_tools.SELECT_DECISION,
                mg_tools.SELECT_DECISION_TEXT,
                selection.SELECT_REPLY,
            )
            kind = "decision"
        elif role == "screen":
            tool = DecisionTool(
                mg_tools.SCREEN_DECISION,
                mg_tools.SCREEN_DECISION_TEXT,
                selection.SCREEN_REPLY,
            )
            kind = "screen"
        else:
            tool = DecisionTool(
                mg_tools.TRIM_DECISION,
                mg_tools.TRIM_DECISION_TEXT,
                selection.TRIM_REPLY,
            )
            kind = "compactor"
        return DecisionCall(
            messages=[{"role": "system", "content": instruction}, *material.messages],
            tool=tool,
            kind=kind,
        )

    # ── store side: restore ─────────────────────────────────────────────

    async def store_restore(
        self,
        services: StoreServices,
        stored: Any | None,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """The `restore` RPC's answer: the kept messages replayed from their rows."""
        if stored is None:
            return self._empty_restore(messages)
        try:
            state = self.decode_state(stored)
        except ValueError as exc:
            raise _tool_error(str(exc)) from None
        if not state.kept and state.whole_turns is None:
            return self._empty_restore(messages)
        if state.whole_turns is not None and not state.kept:
            turn_ids = list(state.whole_turns)
            rows, missing = await off_loop(_rows, services.store, turn_ids)
            unreadable_rows = _damaged(rows)
            readable = [row for row in rows if not bool(row.get("unreadable"))]
            kept: list[str] = []
            for row in readable:
                turn_id = int(row["turn_id"])
                count = len(row.get("messages") or ())
                kept.extend(f"{turn_id}.{index}" for index in range(count))
            rebuilt = render_kept(readable, kept, head=_head(messages))
            state = MGState(kept=kept)
        else:
            turn_ids = self.state_turns(state)
            rows, missing = await off_loop(_rows, services.store, turn_ids)
            unreadable_rows = _damaged(rows)
            readable = [row for row in rows if not bool(row.get("unreadable"))]
            rebuilt = render_kept(readable, state.kept, head=_head(messages))
        services.logger.info(
            "restored %d message(s) for %s",
            len(rebuilt) - (1 if _head(messages) else 0),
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
            "state": self.encode_state(state),
            "turns": rows,
            "missing": missing,
            "unreadable": unreadable_rows,
        }

    def _empty_restore(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "messages": list(messages),
            "state": self.encode_state(MGState()),
            "turns": [],
            "missing": [],
            "unreadable": [],
        }

    # ── store side: the rebuild pipeline ────────────────────────────────

    async def store_rebuild(
        self,
        services: StoreServices,
        messages: list[dict[str, Any]],
        state: Any,
        carried: int,
        publish: bool,
        selection_in: Any,
    ) -> dict[str, Any]:
        """The `rebuild` RPC's answer: keep → recall → screen → closure → budget.

        **The decision is asked inside the pipeline.**  The agent's tool is
        parameterless, so there is no caller-supplied keep-list; the decision
        model reads the in-memory document (paged by whole turns), answers a
        keep-list, and the harness closes legality and trims over budget.
        **Both keeps page under the decision model's context limit** so all
        current-context rows and all merged rows are decided, however many
        pages they take.  Recall has no budget control of its own — every
        survivor reaches the screen in hit-rank order.
        """
        if selection_in is not None:
            raise _tool_error(
                "message_granularity takes no selection on its rebuild RPC: its "
                "decision is asked inside the pipeline"
            )
        settings = self.policy.settings
        store = services.store
        usage_text, _pct = context_usage(services.context_tokens, services.prompt_window)
        try:
            in_state = self.decode_state(state)
        except ValueError as exc:
            raise _tool_error(str(exc)) from None
        stored = await off_loop(store.context)
        if stored is not None:
            try:
                self.decode_state(stored)
            except ValueError as exc:
                raise _tool_error(str(exc)) from None
        rows = rows_from_wire(messages, carried=carried)
        in_hand_turns = _turns_of(rows)
        outside = max(await off_loop(store.count) - len(in_hand_turns), 0)
        head = _head(messages)
        head_tokens = estimate_message_tokens(head) if head is not None else 0
        tail_tokens = sum(row.tokens for row in rows if row.turn == _CUR_TURN)
        base_cost = head_tokens + tail_tokens
        budget = int(services.prompt_window * settings.ceiling) - base_cost
        budget_line = (
            f"The message budget for kept saved messages is {max(budget, 0)} tokens "
            f"(ceiling {settings.ceiling:.0%} of {services.prompt_window} prompt "
            f"tokens minus the system prompt and the running turn's tail, which "
            f"cost {base_cost})."
        )
        header = header_text(
            head=head,
            rows=rows,
            budget_line=budget_line,
            usage=usage_text,
        )
        pages = pack_pages(
            rows,
            header=header,
            page_budget=self._page_budget(services, "select", header),
            ask_recall=True,
        )

        keep_ids: set[str] = set()
        recall_condition: dict[str, Any] | None = None
        decisions: list[str] = []
        fixed_in_hand = fixed_rows(rows)
        for page in pages:
            shown = {row.id for row in page.rows}
            answer = await self._ask(
                services, "select", page.document, usage_text, decisions
            )
            if answer is None:
                keep_ids.update(shown)
                continue
            kept, reason = selection.parse_decision(answer, allow_recall=True)
            if kept is None:
                decisions.append(reason)
                keep_ids.update(shown)
                continue
            if page.recall and kept.recall is not None and recall_condition is None:
                recall_condition = kept.recall
            unknown = [mid for mid in kept.keep if mid not in shown]
            if unknown:
                services.logger.info("message_select_kept_ids_unknown ids=%s", unknown)
            known = [mid for mid in kept.keep if mid in shown]
            if kept.keep and not known:
                decisions.append("the keep-list named no message in the document")
                keep_ids.update(shown)
            else:
                keep_ids.update(known)
        decision = decisions[0] if decisions else ""
        first_keep = selection.close(rows, keep_ids, fixed=fixed_in_hand)
        base_rows = [row for row in rows if row.id in first_keep]

        # ── recall ───────────────────────────────────────────────────────
        stage = MGRecallStage()
        recalled_rows: list[Row] = []
        if recall_condition is not None:
            stage = await self._recall_into(
                services, recall_condition, in_hand_turns
            )
            if stage.kept:
                records = await off_loop(_strict_records, store, stage.kept)
                recalled_rows = [
                    row
                    for record in records
                    for row in rows_for_turn(record.turn_id, record.messages)
                ]

        # ── screen ───────────────────────────────────────────────────────
        # The final keep reads the merged rows in priority order: the messages
        # the first keep kept first, then the recalled turns in hit-rank order.
        complete = _ordered_rows([*base_rows, *recalled_rows])
        screen_rows = _priority_rows([*base_rows, *recalled_rows])
        screen = ""
        screen_pages = 0
        final_candidates: set[str]
        if recalled_rows:
            final_candidates, screen, screen_pages = await self._screen(
                services,
                screen_rows,
                complete,
                head,
                usage_text,
                budget_line,
                decisions,
            )
            if screen == "unreadable":
                final_candidates = {row.id for row in complete}
            decision = decision or (decisions[0] if decisions else "")
        else:
            final_candidates = {row.id for row in complete}
        complete_keep = selection.close(
            complete, final_candidates, fixed=fixed_rows(complete)
        )
        historical = [row for row in complete if row.turn != _CUR_TURN]
        historical_keep = [row.id for row in historical if row.id in complete_keep]
        final_ids, trimmed_ids = selection.trim_to_budget(
            historical,
            historical_keep,
            budget=budget,
            fixed=(),
        )

        # ── render and publish ───────────────────────────────────────────
        final_turns = _turns_of_ids(final_ids)
        if final_turns:
            records = await off_loop(_strict_records, store, final_turns)
            rebuilt = render_kept(
                [record.to_wire() for record in records], final_ids, head=head
            )
        else:
            rebuilt = [dict(head)] if head is not None else []
        if carried > 0:
            rebuilt.extend(dict(message) for message in messages[-carried:])
        changed = list(final_ids) != list(in_state.kept)
        new_state = MGState(kept=list(final_ids))
        if publish:
            await off_loop(store.set_context, self.encode_state(new_state))
        recalled_set = {row.id for row in recalled_rows}
        in_hand_set = {row.id for row in rows}
        final_set = set(final_ids)
        kept_count = len(
            (in_hand_set & complete_keep & final_set)
            | ({row.id for row in rows if row.turn == _CUR_TURN})
        )
        rebuilt_tokens = estimate_turn_tokens(rebuilt)
        tokens_text = context_usage(rebuilt_tokens, services.prompt_window)[0]
        if services.tracing:
            await services.trace(
                {
                    "v": TRACE_VERSION,
                    "id": uuid.uuid4().hex,
                    "at": now(),
                    "slife2_version": __version__,
                    "agent": services.agent,
                    "subagent": services.subagent,
                    "model": services.model,
                    "database": str(store.path),
                    "prompt_window": services.prompt_window,
                    "context_tokens": services.context_tokens,
                    "policy": self.policy.name,
                    "policy_kind": self.policy.kind,
                    "settings": asdict(settings),
                    "in_hand": [row.id for row in rows],
                    "outside": outside,
                    "carried": carried,
                    "pages": len(pages),
                    "screen_pages": screen_pages,
                    "keep": [row.id for row in rows if row.id in first_keep],
                    "recall": recall_condition,
                    "recall_status": stage.status,
                    "recall_kept": list(stage.kept),
                    "recalled": [row.id for row in recalled_rows],
                    "screen": screen,
                    "final": list(final_ids),
                    "trimmed": list(trimmed_ids),
                    "tokens": rebuilt_tokens,
                    "changed": changed,
                }
            )
        services.logger.info(
            "recall_rebuilt turns=%d messages=%d published=%s",
            len(final_turns),
            len(final_ids),
            publish,
        )
        return {
            "messages": rebuilt,
            "state": self.encode_state(new_state),
            "changed": changed,
            "kept": kept_count,
            "in_hand": len(rows),
            "recalled_pool": len(recalled_rows),
            "outside": outside,
            "recalled": len(final_set & recalled_set),
            "final_keep": len([m for m in rebuilt if m.get("role") != "system"]),
            "rerank": stage.rerank,
            "screen": screen,
            "decision": decision,
            "reason": "",
            "trimmed": len(trimmed_ids),
            "tokens": tokens_text,
        }

    async def _ask(
        self,
        services: StoreServices,
        role: str,
        document_text: str,
        usage_text: str,
        decisions: list[str],
    ) -> str | None:
        """One page's decision call, or None when the call failed (reason recorded)."""
        material = DecisionMaterial(
            messages=[{"role": "user", "content": document_text}], usage=usage_text
        )
        try:
            if role == "select":
                return await services.ask(
                    services.agent,
                    services.subagent,
                    services.model,
                    material,
                    usage=usage_text,
                )
            return await services.screen(
                services.agent,
                services.subagent,
                services.model,
                material,
            )
        except Unanswered as exc:
            services.logger.info("message_%s_unanswered reason=%s", role, exc.reason)
            decisions.append(exc.reason)
        except Exception as exc:  # noqa: BLE001 — a failed decision keeps the rows
            services.logger.info(
                "message_%s_failed reason=%s", role, failure_text(exc)
            )
            decisions.append(failure_text(exc))
        return None

    async def _screen(
        self,
        services: StoreServices,
        candidates: Sequence[Row],
        complete: Sequence[Row],
        head: Mapping[str, Any] | None,
        usage_text: str,
        budget_line: str,
        decisions: list[str],
    ) -> tuple[set[str], str, int]:
        """The second keep over the complete rows; `(kept ids, status, pages)`.

        Pages are packed from *candidates* in priority order — the messages the
        first keep kept first, then the recalled turns in hit-rank order — and
        every page is asked, so merged rows over one decision call's context
        limit still all reach the decision.
        """
        header = header_text(
            head=head,
            rows=candidates,
            budget_line=budget_line,
            usage=usage_text,
        )
        pages = pack_pages(
            candidates,
            header=header,
            page_budget=self._page_budget(services, "screen", header),
            ask_recall=False,
        )
        kept: set[str] = set()
        status = ""
        for page in pages:
            shown = {row.id for row in page.rows}
            answer = await self._ask(
                services, "screen", page.document, usage_text, decisions
            )
            if answer is None:
                return {row.id for row in complete}, "failed", len(pages)
            parsed, reason = selection.parse_decision(answer, allow_recall=False)
            if parsed is None:
                services.logger.info("recall_screen_unreadable reason=%s", reason)
                decisions.append(reason)
                return {row.id for row in complete}, "unreadable", len(pages)
            unknown = [mid for mid in parsed.keep if mid not in shown]
            if unknown:
                services.logger.info("recall_screen_unknown ids=%s", unknown)
            known = [mid for mid in parsed.keep if mid in shown]
            if parsed.keep and not known:
                services.logger.info(
                    "recall_screen_unreadable reason=the keep-list named no "
                    "message in the document"
                )
                return {row.id for row in complete}, "unreadable", len(pages)
            kept.update(known)
        return kept, status, len(pages)

    async def _recall_into(
        self,
        services: StoreServices,
        condition: dict[str, Any],
        in_hand: Sequence[int],
    ) -> MGRecallStage:
        """Run one recall condition over the turn log; no budget control.

        **A turn is the index unit; its messages become rows.**  The store's
        hybrid retrieval returns turns, the floors gate and rerank them, and
        every survivor is carried to the screen in hit-rank order; the screen
        pages all of them and the final budget trim decides what stays.
        """
        settings = self.policy.settings
        store = services.store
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
            services.logger.info("recall_anchor_ignored anchor=%s", anchor)
            anchor = None
        question = bool(query or sentences)
        stage = MGRecallStage(question=question)
        asker = await services.embedder() if question else None
        if asker is not None:
            stage = replace(
                stage,
                embedder=str(getattr(asker, "identity", "") or ""),
                rerank_model=str(getattr(asker, "rerank_model", "") or ""),
            )
        try:
            ranked = await store.recall(
                query=query,
                sentences=sentences,
                embedder=asker,
                since=since,
                until=until,
                anchor=anchor,
                limit=settings.recall_page_limit,
                exclude=in_hand,
                keyword_weight=settings.keyword_weight,
            )
        except EmptyQuery:
            services.logger.info("recall_query_has_no_term")
            return replace(stage, status="empty_query")
        stage = replace(stage, ranked=list(ranked))
        gated = gate_ranked(ranked, settings.min_similarity)
        order = [turn_id for turn_id, _ in gated]
        stage = replace(stage, gated=list(order))
        if not order:
            return replace(stage, status="no_candidates")
        ask = " ".join(sentences).strip() or query.strip()
        if ask:
            order, rerank, scored = await self._rerank_into(services, order, ask)
            stage = replace(stage, ask=ask, rerank=rerank, scored=scored)
            if not order:
                return replace(stage, status="no_candidates")
        return replace(stage, order=list(order), kept=list(order))

    async def _rerank_into(
        self, services: StoreServices, order: list[int], ask: str
    ) -> tuple[list[int], str, list[tuple[int, float]]]:
        """Reorder the pool with the provider's cross-encoder."""
        settings = self.policy.settings
        if not ask or not order:
            return order, "", []
        if not services.rerank:
            return order, "unavailable", []
        rows = await off_loop(_strict_records, services.store, order)
        ids = [int(record.turn_id) for record in rows]
        documents = [_rerank_text(record.messages) for record in rows]
        try:
            scored = await services.rerank(ask, documents, len(documents))
        except Exception as exc:  # noqa: BLE001 — an optional stage's failure
            services.logger.info("recall_rerank_failed reason=%s", failure_text(exc))
            services.logger.debug("the rerank call raised", exc_info=True)
            return order, "failed", []
        if scored is None:
            return order, "unavailable", []
        if not scored:
            services.logger.info("recall_rerank_empty")
            return order, "empty", []
        every = [(ids[index], float(score)) for index, score in scored]
        kept: list[int] = []
        for index, score in scored:
            if score >= settings.rerank_min_score:
                turn_id = ids[index]
                if turn_id not in kept:
                    kept.append(turn_id)
        if not kept:
            return [], "", every
        return kept, "", every

    def _page_budget(
        self, services: StoreServices, role: str, header: str
    ) -> int:
        """The tokens one page's rows may take: window − instruction − output − header."""
        template = DECISION_TEMPLATES[role]
        instruction = render_instruction(TEMPLATES / template, usage="")
        return max(
            services.prompt_window
            - estimate_text_tokens(instruction)
            - self.policy.settings.decision_output
            - estimate_text_tokens(header),
            1,
        )

    # ── store side: the transient trim ──────────────────────────────────

    async def store_trim(
        self,
        services: StoreServices,
        messages: list[dict[str, Any]],
        state: Any,
        hidden: list[str],
        carried: int = 0,
    ) -> dict[str, Any]:
        """The `trim` RPC's answer: the transient keep over the visible rows.

        The document covers the visible rows of the live list (durable kept
        messages plus the running turn's tail, minus what this turn already
        hid); the model's keep-list is closed (exchanges whole, a turn's opening
        kept, running opening/frontier fixed) and trimmed under the ceiling.
        The dropped ids are the new hidden ids; nothing is persisted.
        """
        settings = self.policy.settings
        try:
            self.decode_state(state)
        except ValueError as exc:
            raise _tool_error(str(exc)) from None
        hidden_set = set(hidden)
        rows = [
            row
            for row in rows_from_wire(messages, carried=carried or None)
            if row.id not in hidden_set
        ]
        usage_text, _pct = context_usage(services.context_tokens, services.prompt_window)
        head = _head(messages)
        head_tokens = estimate_message_tokens(head) if head is not None else 0
        budget = int(services.prompt_window * settings.ceiling) - head_tokens
        budget_line = (
            f"The visible messages may cost at most {max(budget, 0)} tokens "
            f"(ceiling {settings.ceiling:.0%} of {services.prompt_window} prompt "
            f"tokens minus the system prompt, {head_tokens} tokens)."
        )
        if not rows:
            return {
                "dropped": [],
                "seen": 0,
                "decision": "",
                "tokens": context_usage(head_tokens, services.prompt_window)[0],
            }
        header = header_text(
            head=head,
            rows=rows,
            budget_line=budget_line,
            usage=usage_text,
        )
        pages = pack_pages(
            rows,
            header=header,
            page_budget=self._page_budget(services, "trim", header),
            ask_recall=False,
        )
        keep_ids: set[str] = set()
        failures: list[str] = []
        for page in pages:
            shown = {row.id for row in page.rows}
            material = DecisionMaterial(
                messages=[{"role": "user", "content": page.document}],
                usage=usage_text,
            )
            try:
                answer = await services.select(
                    services.agent,
                    services.subagent,
                    services.model,
                    material,
                    usage=usage_text,
                )
            except Unanswered as exc:
                services.logger.info("live_selector_unanswered reason=%s", exc.reason)
                failures.append(exc.reason)
                keep_ids.update(shown)
                continue
            except Exception as exc:  # noqa: BLE001 — a failed selector keeps rows
                services.logger.info(
                    "live_selector_failed reason=%s", failure_text(exc)
                )
                failures.append(failure_text(exc))
                keep_ids.update(shown)
                continue
            parsed, reason = selection.parse_decision(answer, allow_recall=False)
            if parsed is None:
                failures.append(f"the selection could not be read: {reason}")
                keep_ids.update(shown)
                continue
            unknown = [mid for mid in parsed.keep if mid not in shown]
            if unknown:
                services.logger.info("live_selector_unknown ids=%s", unknown)
            known = [mid for mid in parsed.keep if mid in shown]
            if parsed.keep and not known:
                failures.append("the keep-list named no message in the document")
                keep_ids.update(shown)
            else:
                keep_ids.update(known)
        decision = failures[0] if failures else ""
        fixed = fixed_rows(rows)
        closed = selection.close(rows, keep_ids, fixed=fixed)
        final_ids, _trimmed = selection.trim_to_budget(
            rows, closed, budget=budget, fixed=fixed
        )
        final_set = set(final_ids)
        dropped = [row.id for row in rows if row.id not in final_set]
        kept_tokens = head_tokens + sum(
            row.tokens for row in rows if row.id in final_set
        )
        tokens_text = context_usage(kept_tokens, services.prompt_window)[0]
        services.logger.info(
            "live_trim seen=%d dropped=%d decision=%s",
            len(rows),
            len(dropped),
            decision or "ok",
        )
        return {
            "dropped": dropped,
            "hidden": sorted(hidden_set | set(dropped)),
            "seen": len(rows),
            "decision": decision,
            "tokens": tokens_text,
        }

    # ── store side: helpers (none: parameterless tools) ─────────────────

    async def store_helper(
        self,
        services: StoreServices,
        role: str,
        messages: list[dict[str, Any]],
        selectable: list[str] | None,
    ) -> dict[str, Any]:
        """The message-granularity kind has no helper endpoints."""
        raise RuntimeError(
            "message_granularity's harness tools are parameterless; the decision "
            "is asked inside the tool body, and the kind has no helper endpoint"
        )

    # ── the offline replay (none yet) ───────────────────────────────────

    def replay_event(
        self,
        event: Mapping[str, Any],
        store: Any,
        *,
        ceiling: float | None = None,
        relevant: Sequence[int] = (),
    ) -> dict[str, Any]:
        """The message-granularity trace is not the rebuild envelope replay recomputes.

        Its trace records message ids and pages rather than a turn-level funnel;
        an offline replay for this kind is not built yet, so the lane reports
        the event as unreplayable rather than inventing a selection.
        """
        raise ValueError(
            "message_granularity has no offline rebuild replay yet"
        )


_CUR_TURN = CURRENT_PREFIX.rstrip(".")


# ── shared readers, moved with the pipeline ──────────────────────────────────


def _saved_address(mid: str) -> bool:
    """Whether *mid* is a saved turn's message address: `{int}.{int}`."""
    turn, dot, index = mid.partition(".")
    if not dot or not turn.isdigit() or not index.isdigit():
        return False
    return True


def _turn_ids(raw: Any) -> list[int] | None:
    """A list of turn ids, normalised; `None` when any entry is not a whole int."""
    if not isinstance(raw, list):
        return None
    ids: list[int] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        if value not in ids:
            ids.append(value)
    return ids


def _turn_of(mid: str) -> int | None:
    turn, dot, _index = mid.partition(".")
    if not dot or not turn.isdigit():
        return None
    return int(turn)


def _turns_of(rows: Sequence[Row]) -> list[int]:
    """The saved turns those rows belong to, in order."""
    return _turns_of_ids([row.id for row in rows])


def _turns_of_ids(ids: Sequence[str]) -> list[int]:
    turns: list[int] = []
    for mid in ids:
        turn = _turn_of(mid)
        if turn is not None and turn not in turns:
            turns.append(turn)
    return turns


def _ordered_rows(rows: Sequence[Row]) -> list[Row]:
    """Rows in time order: saved turns by id, then the running turn."""
    unique = {row.id: row for row in rows}

    def key(row: Row) -> tuple[int, int, int]:
        if row.turn == _CUR_TURN:
            return (1, 0, row.index)
        try:
            return (0, int(row.turn), row.index)
        except ValueError:
            return (0, 0, row.index)

    return sorted(unique.values(), key=key)


def _priority_rows(rows: Sequence[Row]) -> list[Row]:
    """Rows in the given order, each id once (the first occurrence wins)."""
    seen: set[str] = set()
    ordered: list[Row] = []
    for row in rows:
        if row.id in seen:
            continue
        seen.add(row.id)
        ordered.append(row)
    return ordered


def _head(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The caller's system message, if it leads with one."""
    if messages and messages[0].get("role") == "system":
        return messages[0]
    return None


def _rows(
    store: TurnStore, turn_ids: list[int]
) -> tuple[list[dict[str, Any]], list[int]]:
    """The stored rows, with damage carried rather than dropped."""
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


def render_kept(
    rows: Sequence[Mapping[str, Any]],
    kept: Sequence[str],
    *,
    head: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The messages of the kept addresses, rendered from their stored rows.

    Shared by restore and the rebuild: each turn's opening message (index 0)
    carries its `[TURN:]` footnote, every kept message carries its `_mid`
    (`{turn_id}.{index}`), and the rows render in the given order with kept
    messages at their original positions — the same footnote and id a live
    turn gets, so a restored list and a rebuilt one are the same conversation.
    """
    wanted = set(kept)
    built: list[dict[str, Any]] = [dict(head)] if head else []
    for turn in rows:
        messages = list(turn.get("messages") or [])
        if not messages:
            continue
        turn_id = int(turn.get("turn_id") or 0)
        note = turn_note(
            turn_id,
            str(turn.get("created_at") or ""),
            turn.get("completed_at"),
            str(turn.get("channel") or ""),
        )
        for index, message in enumerate(messages):
            mid = f"{turn_id}.{index}"
            if mid not in wanted:
                continue
            carried = dict(message)
            carried["_mid"] = mid
            if index == 0 and note:
                carried["content"] = with_note(carried.get("content"), note)
            built.append(carried)
    return built


def _rerank_text(messages: list[dict[str, Any]]) -> str:
    """The exchange a cross-encoder judges: the question and the answer, clipped."""
    question, answer = user_message(messages), assistant_message(messages)
    if question and answer:
        share = (RERANK_DOC_CHARS - len("\n\n")) // 2
        return "\n\n".join([question[:share], answer[:share]])
    only = question or answer
    return only[:RERANK_DOC_CHARS]


def _read_count(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise unreadable("the context store", "report the rebuild's counts", payload)
    return value


def _tool_error(sentence: str) -> ToolError:
    return ToolError(sentence)
