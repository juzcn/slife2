"""The context-engineering lab: trace, offline replay, and the eval lane.

**Everything here is inert until asked for.**

* `slife2.lab.trace` — one JSONL event per rebuild, written by the context
  plugin when the home's `context.yaml` says `trace.enabled: true`: the
  decision, the candidate pool with its scores and costs, the budget
  arithmetic, the selection, the rendered estimate, an event id and the
  embedding/reranker model facts.  Research data, written outside `turns.db`.
* `slife2.lab.replay` — offline replay of those events through named policy
  definitions and ceiling settings, with intervals, paired comparisons,
  relevance-labeled recall metrics and CSV exports; `python -m
  slife2.lab.replay`.
* `slife2.lab.labels` — the JSONL relevance labels a recall evaluation reads.
* `slife2.lab.cases` and `slife2.lab.eval` — the eval lane: a YAML case format
  and a live matrix that runs cases through the real turn pipeline under each
  named policy, recording model calls and tracking `context.yaml`'s trace,
  with success, context-recall and cost metrics; `python -m slife2.lab.eval`.
* `slife2.lab.analysis` — the bootstrap intervals, paired tests and retrieval
  metrics both reports use.

The config itself is not here: `context.yaml` is a home file beside
`slife2.yaml`, delivered with it and read by `slife2.libs.host.context_config`.
Each context surface in it (`tool_schema.tool_load`, `messages.tool_result`,
`messages.live_context`) defines and selects its own policy; policies implement
the surface protocols in `slife2.libs.turn.policy`.
"""
