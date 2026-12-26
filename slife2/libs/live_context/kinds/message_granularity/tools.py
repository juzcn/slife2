"""The message_granularity kind's tool vocabulary: names, descriptions, decision tools.

**The agent's harness tools are parameterless.**  The agent never sees or names
a message id: `_context_select` (the durable selection of the live context) and
`_context_trim` (the transient trim of the running turn's view) take no
arguments, and calling one asks the decision model inside the tool body over an
in-memory message document.  `context_usage` is the same read every kind gives
its model, with this kind's wording.

**The decision model's forced tools are internal.**  The one-shot decision
calls advertise `_message_select`, `_message_screen` and `_message_trim` — names
no agent ever sees — with the keep-list schemas in `selection.py`; their calls
are consumed inside the pipeline and never enter a conversation.
"""

from __future__ import annotations

from typing import Any

#: The durable selection: parameterless, agent-callable, automatic at the first
#: boundary of a turn.
CONTEXT_SELECT = "_context_select"

#: The transient trim: parameterless, agent-callable, automatic when the
#: running turn's view crosses `compact_at`.
CONTEXT_TRIM = "_context_trim"

#: The model's own read of how full its view is.
CONTEXT_USAGE = "context_usage"

#: The model-facing description of `_context_select`.
CONTEXT_SELECT_TEXT = (
    "Rebuild the conversation's live context — the saved messages this turn "
    "runs on. A decision model reads the message rows and keeps the ones the "
    "current work needs, recalling earlier turns from the turn log when it "
    "needs them; the harness enforces legality and the message budget. The "
    "answer reports how many messages were kept and the context's estimated "
    "`message tokens`. It takes no arguments."
)

#: The model-facing description of `_context_trim`.
CONTEXT_TRIM_TEXT = (
    "Drop what this turn no longer needs from the view its later calls are "
    "sent. A decision model reads the visible message rows and keeps the ones "
    "the turn still needs; the dropped messages leave this turn's view only — "
    "the record and the next turn keep every one of them. The answer reports "
    "how many left the view and the view's estimated `message tokens`. It "
    "takes no arguments. `_context_select` edits the durable context instead."
)

#: The model-facing description of `context_usage`.
CONTEXT_USAGE_TEXT = (
    "Report the last model call's measured token usage — the whole request, "
    "tool schemas included — its share of the prompt budget, and the fraction "
    "at which the harness trims the view automatically. Call it when deciding "
    "whether to run `_context_trim` early."
)

#: The schema of a tool that takes no arguments.
EMPTY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}

#: The decision model's internal forced tools.  Not agent tools: declared in no
#: tool list, written into no conversation; the model sees each one only in its
#: forced call's tool spec.
SELECT_DECISION = "_message_select"
SELECT_DECISION_TEXT = (
    "Keep the messages the current work needs from the message rows shown, and "
    "ask the turn log for earlier turns when it needs them. The answer is the "
    "keep-list: a message not named is left out."
)

SCREEN_DECISION = "_message_screen"
SCREEN_DECISION_TEXT = (
    "Keep the messages the current work truly needs from the complete message "
    "rows — first the ones kept from the conversation in hand, then the ones "
    "recalled from the turn log in hit-rank order. The answer is the final "
    "keep-list: a message not named is left out."
)

TRIM_DECISION = "_message_trim"
TRIM_DECISION_TEXT = (
    "Keep the messages this turn's later calls need from the visible message "
    "rows. The answer is the keep-list: a message not named is hidden from this "
    "turn's view (the record keeps it)."
)
