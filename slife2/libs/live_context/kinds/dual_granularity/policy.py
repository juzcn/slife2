"""The `dual_granularity` live-context kind: turns rebuilt whole, messages compacted from the view.

The shipped `messages.live_context` kind.  Its policy arithmetic is
`DualGranularityPolicy`; its decision schemas and parses are beside it in
`decisions.py` and its compact view rules in `compact.py`.  A definition in
`context.yaml` selecting this kind changes no behaviour an agent or an operator
can observe.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from slife2.libs.live_context.contract import HarnessTool
from slife2.libs.live_context.kinds.dual_granularity import compact, decisions
from slife2.libs.live_context.kinds.dual_granularity import tools as dual_tools
from slife2.libs.live_context.kinds.dual_granularity.settings import (
    DualGranularitySettings,
)
from slife2.libs.turn.context import messages_from_turns
from slife2.libs.turn.messages import Message
from slife2.libs.turn.tokens import estimate_turn_tokens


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
    settings: DualGranularitySettings = field(default_factory=DualGranularitySettings)

    @property
    def kind(self) -> str:
        return "dual_granularity"

    def tools(self) -> tuple[HarnessTool, ...]:
        return (
            HarnessTool(
                role="select",
                name=dual_tools.CONTEXT_REBUILD,
                description=dual_tools.CONTEXT_REBUILD_TEXT,
                schema=decisions.RECALL_REPLY,
                helper=dual_tools.CONTEXT_REBUILD_HELPER,
            ),
            HarnessTool(
                role="trim",
                name=dual_tools.CONTEXT_COMPACT,
                description=dual_tools.CONTEXT_COMPACT_TEXT,
                schema=self.compact_schema(),
                helper=dual_tools.CONTEXT_COMPACT_HELPER,
            ),
            HarnessTool(
                role="usage",
                name=dual_tools.CONTEXT_USAGE,
                description=dual_tools.CONTEXT_USAGE_TEXT,
                schema=dual_tools.EMPTY_SCHEMA,
            ),
        )

    def required_tools(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self.tools())

    def model_visible_tools(self) -> tuple[str, ...]:
        return tuple(
            tool.name for tool in self.tools() if tool.name.startswith("_")
        )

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
        return messages_from_turns(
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
