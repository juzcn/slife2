"""The dual_granularity kind's harness tools: names, descriptions, helpers, templates.

**The kind owns its tool vocabulary.**  The names the agent server serves, the
descriptions the model reads, the helper endpoints the harness asks before a
pair is written, and the forced tool names of the decision calls are all this
kind's; shared code reads them through `MessagesPolicy.tools()`
(`slife2.libs.live_context.contract`).  A different kind names its own tools.
"""

from __future__ import annotations

from typing import Any

#: The context compaction, by name.
#:
#: **One of the two harness tools whose model call is a second trigger rather
#: than an accident.**  The agent server calls it when a turn's measured context
#: crosses the selected policy's `compact_at`, and the model may call it itself:
#: the tool is
#: declared, a provider can hand us the call, and the call does exactly what the
#: harness's would have done.  Spelled once for `CHECK_NEW_INPUT`'s reason — the
#: agent server serves it, the task serves its own body, and the loop writes the
#: pair under it.
#:
#: **And one of the two tools a decision call is made for.**  The harness asks
#: its helper (`CONTEXT_COMPACT_HELPER`) for the selection — the same tool, forced,
#: over the live view — and calls `_context_compact` with it; the tool body asks
#: nothing.  The decision call costs a second model call, logged by the model
#: server under `kind=compactor` and not added to the turn's own bill;
#: `_context_rebuild`'s decision is the same arrangement under `kind=decision`.
CONTEXT_COMPACT = "_context_compact"

#: The two argument-assembly helpers: the harness's way of asking the decision
#: model for a parameterized harness tool's arguments.
#:
#: **`__` marks a helper as agent-invisible.**  A helper is not a harness tool:
#: the agent never sees it in its tool list (the audience gate keeps an
#: unmarked tool off the model's side — see `slife2.libs.plugin.audience`), no
#: pair is written under its name, and its instruction never enters the
#: conversation.  The harness calls it before the automatic call to assemble
#: `_context_rebuild`'s `keep`/`recall` or `_context_compact`'s `compact`, and
#: writes the tool's own pair with what it returned.
#:
#: **A helper's only failure is its own LLM call failing.**  When that happens
#: the harness still writes the tool's pair — the failure counts against the
#: tool the agent knows — and its result is `argument assembly failed:
#: <reason>`; the tool is not executed.  Arguments the model did return are
#: passed to the tool as they are: a selection the tool cannot read is the
#: tool's error, where the model's own call is checked too.
CONTEXT_REBUILD_HELPER = "__context_rebuild_helper"
CONTEXT_COMPACT_HELPER = "__context_compact_helper"

#: The model-facing description of `_context_compact`, and the decision call's
#: tool description — **one text for both callers**, for `CONTEXT_REBUILD_TEXT`'s
#: reason.  **The rules are the schema's** (`MessagesPolicy.compact_schema`; the
#: shipped kind builds it in `slife2.libs.live_context.kinds.dual_granularity.compact.live_schema`):
#: the model's own call sees this description and the parameters, never the
#: template.
CONTEXT_COMPACT_TEXT = (
    "Drop messages from the view the turn running's later calls are sent. The "
    "answer says how many left the view and the view's estimated `message "
    "tokens`; the record and the live list keep every one, and the next turn "
    "starts from the full conversation. `_context_rebuild` edits the durable "
    "context instead."
)

#: The durable counterpart of `_context_compact`: the tool that edits the
#: **historical turns** the conversation is made of.  `_context_compact` hides
#: messages from the turn's view — historical or current — and forgets them at
#: the turn's end; this drops and recalls turns in the live context itself, and
#: the selection is what the conversation comes back to.  The turn running is
#: never touched — it has no id yet — so it is carried verbatim while the
#: history is rebuilt.
CONTEXT_REBUILD = "_context_rebuild"

#: The model-facing description of `_context_rebuild`, **one text for both
#: callers**: the model in a turn (which may call it with a selection of its
#: own) and the decision call (which is forced to fill the same selection).
#: A call with no selection is refused in both cases; the task, the decision
#: order and the field rules are the schema's (`slife2.libs.live_context.kinds.dual_granularity.decisions.RECALL_REPLY`).
CONTEXT_REBUILD_TEXT = (
    "Rebuild the conversation's live context — the historical turns this turn "
    "runs on. The answer reports `keep in hand K/M`, `recalled R/O`, "
    "`final keep F` and the context's estimated `message tokens`; a selection "
    "that cannot be applied is the tool's error, with its reason."
)

#: The recall screen's forced tool: **not a tool of the agent's turn.**  It is
#: not declared in the tool list the agent runs with and the agent never calls
#: it; the decision model sees its name, description and schema only in the
#: screen call's forced tool spec, as the provider's forced choice requires.
#: It is the internal structured call `_context_rebuild` makes after the recall
#: funnel — the second keep over the complete context (the turns kept in hand
#: and the recalled ones, in time order), answering an explicit `keep.turn_ids`
#: list (`[]` keeps none); that keep is authoritative.  Its call is consumed
#: inside the context plugin (nothing is written into the conversation), so it
#: needs
#: no audience mark, no place in the agent's list and no pair; the name,
#: description and schema exist to make the provider's forced call structured.
RECALL_SCREEN = "_recall_screen"

#: The description of the recall screen's forced call; the field rules are the
#: schema's (`slife2.libs.live_context.kinds.dual_granularity.decisions.SCREEN_REPLY`).
RECALL_SCREEN_TEXT = (
    "Keep the turns the current work truly needs from the complete context — "
    "the turns kept in hand and the recalled ones, in time order. The answer "
    "is the final keep: a turn it does not name is left out."
)

#: The model's own read of how full its view is, and the threshold it will be
#: compacted at.  **A read, not a decision tool**: nothing calls it but the
#: model, it has no automatic pass, and its answer writes nothing.  The figure
#: is the provider's own measurement, the one the status bar and the automatic
#: pass read; the reports' `~` figures cover the views no call has measured.
CONTEXT_USAGE = "context_usage"

#: The model-facing description of `context_usage`: when to ask.  A call takes
#: no arguments, so the description is the whole of its interface.
CONTEXT_USAGE_TEXT = (
    "Report the last model call's measured token usage — the whole request, "
    "tool schemas included — its share of the prompt budget, and the fraction "
    "at which the harness compacts automatically. Call it when deciding "
    "whether to run `_context_compact` early."
)

#: The schema of a tool that takes no arguments.
EMPTY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}
