"""The `message_granularity` live-context kind: the context is a message keep-list.

The same keep -> recall -> screen logic as `dual_granularity`, with the message
as the selection unit.  The kind's package owns:

* `policy.py` — `MessageGranularityPolicy`, the pure arithmetic and the
  parameterless harness tools;
* `settings.py` — the kind's definition fields (the shared six plus the
  decision output reservation);
* `document.py` — the in-memory message document: one row per message (`id`,
  `role`, `kind`, `tokens`, full `text`), a per-page header (full system
  prompt, budget/usage, current work, in-hand turn index) and paging by whole
  turns under the decision input budget (message boundaries, then numbered
  parts for one over-budget message) — both keeps page every row;
* `selection.py` — the keep-list schemas and parse, the legality closure (a
  tool exchange whole, a kept message keeps its turn's opening, fixed rows
  always kept), the budget trim (whole atoms earliest-first, never a refusal)
  and the reports;
* `runtime.py` — `MGState` and `MessageGranularityRuntime`: the live-state
  codec (`kept` message addresses `T.N`, transient `hidden`), the agent-side
  turn helpers and tool bodies, and the store-side `restore`/`rebuild`/`trim`
  pipeline with its trace;
* `tools.py` and `templates/` — the names, descriptions, internal forced
  decision tools and the one-shot contract templates.

**The agent never sees a message id.**  `_context_select` and `_context_trim`
are parameterless; calling one asks the decision model inside the tool body
over the document, and the harness enforces sequence legality and the token
budget.  The answer is a keep-list; the decision is one-shot and never the
agent's own conversation array.
"""

from __future__ import annotations

from slife2.libs.live_context.kinds.message_granularity.policy import (
    MESSAGE_GRANULARITY,
    MessageGranularityPolicy,
)
from slife2.libs.live_context.kinds.message_granularity.settings import (
    MessageGranularitySettings,
)

__all__ = [
    "MESSAGE_GRANULARITY",
    "MessageGranularityPolicy",
    "MessageGranularitySettings",
]
