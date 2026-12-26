"""The `message_granularity` live-context kind: the context is a message keep-list.

The same keep → recall → screen logic as `dual_granularity`, with the message
as the selection unit.  Its policy arithmetic is `MessageGranularityPolicy`;
its document, paging, closure and budget trim are beside it in `document.py`
and `selection.py`, and its flow is `runtime.py`.

The message address scheme is the shared one — a saved turn's message is
`{turn_id}.{index}`, the running turn's `cur.{index}` from its opening — but
the agent never sees an id: the kind's harness tools are parameterless and the
decision model reads an in-memory message document.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from slife2.libs.live_context.contract import (
    HarnessTool,
    opening_index,
)
from slife2.libs.live_context.kinds.message_granularity import selection
from slife2.libs.live_context.kinds.message_granularity import tools as mg_tools
from slife2.libs.live_context.kinds.message_granularity.document import (
    CURRENT_PREFIX,
    exchange_members,
    rows_of_view,
    view_messages,
)
from slife2.libs.live_context.kinds.message_granularity.settings import (
    MessageGranularitySettings,
)
from slife2.libs.turn.context import context_usage, messages_from_turns, normalise_mids
from slife2.libs.turn.messages import Message
from slife2.libs.turn.tokens import estimate_turn_tokens


@dataclass(frozen=True)
class MessageGranularityPolicy:
    """The message-granularity kind: messages are the unit a context selects.

    The rebuild half's arithmetic is the shared contract's — the message budget
    and the closure are the runtime's (`selection.py`), and the recall funnel
    no longer drops a turn by whole-turn cost: the screen shows every recalled
    candidate's messages and the message budget decides after it, so `fit`
    keeps every ranked candidate.  The compaction half exposes the view rules
    the shared tool contract reads, without annotating the messages: the agent
    never sees a message id.
    """

    name: str = "message_granularity"
    settings: MessageGranularitySettings = field(
        default_factory=MessageGranularitySettings
    )

    @property
    def kind(self) -> str:
        return "message_granularity"

    def tools(self) -> tuple[HarnessTool, ...]:
        return (
            HarnessTool(
                role="select",
                name=mg_tools.CONTEXT_SELECT,
                description=mg_tools.CONTEXT_SELECT_TEXT,
                schema=mg_tools.EMPTY_SCHEMA,
            ),
            HarnessTool(
                role="trim",
                name=mg_tools.CONTEXT_TRIM,
                description=mg_tools.CONTEXT_TRIM_TEXT,
                schema=mg_tools.EMPTY_SCHEMA,
            ),
            HarnessTool(
                role="usage",
                name=mg_tools.CONTEXT_USAGE,
                description=mg_tools.CONTEXT_USAGE_TEXT,
                schema=mg_tools.EMPTY_SCHEMA,
            ),
        )

    def required_tools(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self.tools())

    def model_visible_tools(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self.tools() if tool.name.startswith("_"))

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
        """Every candidate the recall found: the message budget decides after the screen.

        Unlike the dual kind, a turn is not dropped whole for costing more than
        the recall's remaining headroom — the screen shows all its messages
        beside the kept ones, and the message-level budget trims only what the
        final keep leaves over.
        """
        return [int(turn_id) for turn_id in ranked]

    def render(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        head: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return messages_from_turns(rows, head=head, message_id=self.turn_message_id)

    def turn_message_id(self, turn_id: int, index: int) -> str:
        return f"{int(turn_id)}.{int(index)}"

    def live_id(self, messages: Sequence[Message], index: int) -> str:
        """The internal id of the message at *index* (never shown to the agent)."""
        if index < len(messages) and messages[index].mid:
            return messages[index].mid
        at = opening_index(messages)
        if at is None or index < at:
            return ""
        return f"{CURRENT_PREFIX}{index - at}"

    def compact_schema(self) -> dict[str, Any]:
        """The agent's trim tool takes no arguments; ids are never shown to the model."""
        return dict(mg_tools.EMPTY_SCHEMA)

    def compact_view(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
    ) -> list[Message]:
        return view_messages(messages, hidden)

    def compact_selectable(self, view: Sequence[Message]) -> list[str]:
        return selection.selectable_ids(view)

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
        if compact_at <= 0 or held:
            return None
        if last_tokens < prompt_window * compact_at:
            return None
        projected = self.compact_view(messages, hidden)
        selectable = self.compact_selectable(projected)
        return (projected, selectable) if selectable else None

    def compact_unknown(
        self,
        selectable: Collection[str],
        ids: Collection[str],
        hidden: Collection[str] = (),
    ) -> list[str]:
        offered = set(selectable) | set(hidden)
        return [mid for mid in ids if mid not in offered]

    def compact_apply(
        self,
        view: Sequence[Message],
        hidden: Collection[str],
        ids: Sequence[str],
    ) -> tuple[list[str], list[list[str]]]:
        """The ids a drop-list hides, keeping a half-named tool exchange whole."""
        chosen = set(normalise_mids(ids))
        rows = rows_of_view(view)
        held: list[list[str]] = []
        for group in exchange_members(rows):
            present = [mid for mid in group if mid in {row.id for row in rows}]
            named = [mid for mid in present if mid in chosen]
            if named and len(named) != len(present):
                held.append(sorted(present))
        kept = {mid for group in held for mid in group}
        applied = [mid for mid in ids if mid not in kept and mid not in hidden]
        return applied, held

    def compact_usage(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        prompt_window: int,
    ) -> str:
        shown = self.compact_view(messages, hidden)
        return context_usage(
            estimate_turn_tokens([message.to_record() for message in shown]),
            prompt_window,
        )[0]


#: Production's shipped `message_granularity` definition, for a built-in base.
MESSAGE_GRANULARITY = MessageGranularityPolicy()
